"""
test_equivalence.py: E0, is the batching engine correct?

    python test_equivalence.py            # full run, writes results/e0_correctness.json
    python test_equivalence.py --quick    # small smoke run, writes results/e0_quick.json

(a) Logits match Hugging Face GPT-2 (post 1's forward and the engine's prefill).
(b) Token for token: every request served by the static and the continuous
    batcher (and the engine's own batch-of-one), under a real Poisson arrival
    trace, against post 1's generate_cached run one request at a time.
    For each mismatch: first diverging position and the reference's top-1 minus
    top-2 logit gap there.
(c) The same in float64, where rounding cannot flip an argmax: any mismatch
    there is a logic bug.
(d) Teacher forcing: the batched runs are fed the reference tokens, and every
    logit row is compared with the reference's logit row for the same prefix.
Plus targeted checks: softmax kernels at every attention width, cache bytes,
grouped prefill into scattered slots, a hand-made schedule (slot reuse by a
shorter prompt, holes), stale-cache poisoning, and "decode does not copy the
cache".

float64 note: torch 2.5.1's CUDA softmax is wrong for many float64 widths
>= 513 (it reads past its input). The float64 runs therefore swap torch.softmax
for an equivalent plain-op version (softmax_fp64_safe), for the reference and
the engine alike. float32, which every experiment uses, is checked to be right
at every width and is left alone.

Exits non-zero if any check fails. fp32 mismatches are not failures by
themselves: a mismatch fails only if it cannot be a rounding flip, i.e. the
reference's top-1/top-2 gap there is larger than twice the largest batched vs
batch-of-one logit difference measured under teacher forcing.
fp64 must match everywhere, with teacher-forced logit differences below 1e-9.
fp32 teacher-forced differences must stay below 10 x (eps32 / eps64) x the fp64
difference of the same scheduler: rounding scales with machine epsilon, a logic
bug does not.
"""

import argparse
import copy
import json
import os
import sys
import time

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

from model import GPT, GPTconfig, load_hf_weights, generate_cached
from engine import Engine, Request, ContinuousBatcher, StaticBatcher, BatchOfOne, summarize
from workload import TEXT_URL, load_corpus, make_trace, text_sha256

DEV = "cuda"
OUT = "results"
FAILS = []

# torch 2.5.1's CUDA softmax reads past the end of float64 inputs for many odd
# last-dim sizes >= 513 (test_softmax_kernels shows which; it can even crash with
# an illegal memory access), so float64 results at long context depend on
# whatever sits in memory after the scores. float32 is not affected. In this
# process the float64 kernel is never called: both the reference (post 1's
# unchanged code) and the engine get this replacement, the same math in plain ops.
_torch_softmax = torch.softmax


def softmax_fp64_safe(x, dim, *args, **kwargs):
    if x.dtype == torch.float64 and x.is_cuda:
        e = (x - x.amax(dim=dim, keepdim=True)).exp()
        return e / e.sum(dim=dim, keepdim=True)
    return _torch_softmax(x, dim, *args, **kwargs)


torch.softmax = softmax_fp64_safe     # float32 calls still go to torch's own kernel


def check(ok, what):
    print(("  ok    " if ok else "  FAIL  ") + what, flush=True)
    if not ok:
        FAILS.append(what)
    return bool(ok)


def poison(engine, seed=1):
    """Fill the whole cache and token buffer with large random garbage. If any
    stale column were visible to attention, the outputs would change."""
    g = torch.Generator(device=engine.device).manual_seed(seed)
    engine.cache.K.normal_(0, 10, generator=g)
    engine.cache.V.normal_(0, 100, generator=g)
    engine.tokens.random_(0, 50257, generator=g)


def t(x):
    return torch.tensor(x, device=DEV)


# =============================================================================
# Reference: post 1's concat cache, one request at a time
# =============================================================================

@torch.no_grad()
def reference_tokens(model, trace):
    return {r.rid: generate_cached(model, t([r.prompt]), r.max_new_tokens)[0, len(r.prompt):].tolist()
            for r in trace}


@torch.no_grad()
def reference_logits(model, trace, ref):
    """The same concat-cache path, fed the reference tokens, keeping every
    logit row. REF[offsets[rid] + k] produces output token k of request rid."""
    offsets, total = {}, 0
    for r in trace:
        offsets[r.rid] = total
        total += r.max_new_tokens
    vocab = model.lm_head.weight.size(0)
    REF = torch.empty(total, vocab, dtype=model.lm_head.weight.dtype, device=DEV)
    for r in trace:
        o, seq = offsets[r.rid], t(ref[r.rid])
        logits, kvs = model(t([r.prompt]))
        REF[o] = logits[0, -1]
        for j in range(r.max_new_tokens - 1):
            logits, kvs = model(seq[j].view(1, 1), kvs)
            REF[o + j + 1] = logits[0, -1]
    gap, am = [], []
    for chunk in REF.split(2048):
        top2 = chunk.topk(2, dim=-1).values
        gap.append((top2[:, 0] - top2[:, 1]).double())
        am.append(chunk.argmax(dim=-1))
    gap, am = torch.cat(gap).cpu().tolist(), torch.cat(am).cpu().tolist()
    flat_ref = [x for r in trace for x in ref[r.rid]]
    gaps = {r.rid: gap[offsets[r.rid]:offsets[r.rid] + r.max_new_tokens] for r in trace}
    return REF, offsets, gaps, am == flat_ref


class TeacherForcedCompare:
    """on_logits hook: for every emitted position, max |batched - reference| over
    the vocabulary, and whether the two argmaxes agree."""

    def __init__(self, REF, offsets):
        self.REF, self.offsets = REF, offsets
        self.diff = torch.full((REF.size(0),), float("nan"), dtype=torch.float64, device=DEV)
        self.agree = torch.zeros(REF.size(0), dtype=torch.bool, device=DEV)

    def __call__(self, kind, logits, rows, rids, ks):
        if not rows:
            return
        tgt = t([self.offsets[r] + k for r, k in zip(rids, ks)])
        L, Rf = logits[t(rows)], self.REF[tgt]
        self.diff[tgt] = (L - Rf).abs().amax(dim=-1).double()
        self.agree[tgt] = L.argmax(dim=-1) == Rf.argmax(dim=-1)


def coverage(run):
    """What the run exercised: admits and evicts while others decode, slot reuse,
    mixed-length prefill groups, holes in the slot prefix."""
    reqs, steps = run["requests"], run["steps"]
    pre = [s for s in steps if s["kind"] == "prefill"]
    dec = [s for s in steps if s["kind"] == "decode"]
    by_slot = {}
    for r in sorted(reqs, key=lambda r: r["admit_time"]):
        by_slot.setdefault(r["slot"], []).append(r)
    pairs = [(a, b) for occ in by_slot.values() for a, b in zip(occ, occ[1:])]
    return dict(
        prefill_steps=len(pre), decode_steps=len(dec),
        midflight_admits=sum(s["n_live"] > s["n_tokens"] for s in pre),
        multi_request_groups=sum(len(s["rids"]) > 1 for s in pre),
        mixed_length_groups=sum(len(set(s["prompt_lens"])) > 1 for s in pre),
        midflight_evicts=sum(any(q["admit_time"] < r["evict_time"] < q["evict_time"] for q in reqs)
                             for r in reqs),
        slot_reuses=len(pairs),
        reuse_with_shorter_prompt=sum(b["prompt_len"] < a["prompt_len"] for a, b in pairs),
        reuse_shorter_than_stale_rows=sum(b["prompt_len"] < a["prompt_len"] + a["max_new_tokens"] - 1
                                          for a, b in pairs),
        decode_steps_with_holes=sum(s["hi"] > s["n_rows"] for s in dec),
        max_hi=max((s["hi"] for s in dec), default=0),
        max_attn_len=max((s["attn_len"] for s in dec), default=0),
    )


# =============================================================================
# Token-for-token suite
# =============================================================================

def run_suite(label, model, trace, schedulers, tf_limit, tf_bound_factor=2.0):
    """Reference once, then every scheduler: a free run (compare tokens) and a
    teacher-forced run (compare logits). tf_limit: upper bound for the
    teacher-forced max logit difference (a number, or one per scheduler)."""
    print(f"\n[{label}] {len(trace)} requests, {sum(r.max_new_tokens for r in trace)} output tokens", flush=True)
    t0 = time.time()
    ref = reference_tokens(model, trace)
    print(f"[{label}] reference generate_cached: {time.time() - t0:.1f} s", flush=True)
    t0 = time.time()
    REF, offsets, gaps, reproducible = reference_logits(model, trace, ref)
    print(f"[{label}] reference logits (teacher-forced concat cache): {time.time() - t0:.1f} s", flush=True)
    check(reproducible, f"{label}: argmax of recomputed reference logits == generate_cached tokens")
    all_gaps = [g for r in trace for g in gaps[r.rid]]
    out = dict(n_requests=len(trace), n_tokens=len(all_gaps), reference_reproducible=reproducible,
               ref_gap_min=min(all_gaps), schedulers={})

    for name, make in schedulers:
        sched = make()
        t0 = time.time()
        free = sched.run(trace)
        wall_free = time.time() - t0
        tf = TeacherForcedCompare(REF, offsets)
        t0 = time.time()
        sched.run(trace, forced=ref, on_logits=tf)
        wall_tf = time.time() - t0
        diff, agree = tf.diff.cpu().tolist(), tf.agree.cpu().tolist()
        check(all(d == d for d in diff), f"{label}/{name}: teacher-forced run produced every position exactly once")
        tf_max = max(diff)
        bound = tf_bound_factor * tf_max

        outputs = {r["rid"]: r["output"] for r in free["requests"]}
        check(all(len(outputs[r.rid]) == r.max_new_tokens for r in trace), f"{label}/{name}: output lengths")
        mism = []
        for r in trace:
            a, b = ref[r.rid], outputs[r.rid]
            if a != b:
                k = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
                o = offsets[r.rid] + k
                mism.append(dict(rid=r.rid, prompt_len=len(r.prompt), max_new_tokens=r.max_new_tokens,
                                 first_divergence=k, ref_token=a[k], batched_token=b[k],
                                 ref_top2_gap=gaps[r.rid][k], tf_logit_diff_at_k=diff[o],
                                 tf_argmax_agrees_at_k=agree[o],
                                 tokens_equal_after=sum(x == y for x, y in zip(a[k:], b[k:])),
                                 explained=gaps[r.rid][k] <= bound))
        flips = [dict(rid=r.rid, k=k, ref_top2_gap=gaps[r.rid][k], tf_logit_diff=diff[offsets[r.rid] + k])
                 for r in trace for k in range(r.max_new_tokens) if not agree[offsets[r.rid] + k]]
        n_match = len(trace) - len(mism)
        cov = coverage(free)
        res = dict(n_match=n_match, n_requests=len(trace), mismatches=mism,
                   tf_max_logit_diff=tf_max, tf_mean_logit_diff=sum(diff) / len(diff),
                   tf_argmax_disagreements=flips,
                   ref_positions_with_gap_below_bound=sum(g <= bound for g in all_gaps),
                   coverage=cov, summary_free=summarize(free),
                   config=free["config"], wall_free_s=wall_free, wall_tf_s=wall_tf)
        out["schedulers"][name] = res
        print(f"[{label}/{name}] tokens: {n_match}/{len(trace)} requests match | "
              f"teacher-forced max|dlogit| {tf_max:.3e}, argmax disagreements {len(flips)} | "
              f"free {wall_free:.1f} s, tf {wall_tf:.1f} s", flush=True)
        for m in mism:
            print(f"     mismatch rid {m['rid']}: first divergence at token {m['first_divergence']} "
                  f"(of {m['max_new_tokens']}), ref gap {m['ref_top2_gap']:.3e}, "
                  f"tf diff there {m['tf_logit_diff_at_k']:.3e}, explained={m['explained']}", flush=True)
        print(f"     coverage {cov}", flush=True)
        if label.startswith("fp64"):
            check(n_match == len(trace), f"{label}/{name}: every request matches token for token")
            check(not flips, f"{label}/{name}: no teacher-forced argmax disagreement")
        else:
            check(all(m["explained"] for m in mism),
                  f"{label}/{name}: every mismatch sits on a gap <= {tf_bound_factor} x max teacher-forced diff")
        limit = tf_limit[name] if isinstance(tf_limit, dict) else tf_limit
        res["tf_limit"] = limit
        check(tf_max < limit, f"{label}/{name}: teacher-forced max logit diff {tf_max:.3e} < {limit:.3e}")
        if name == "continuous":
            for key in ("midflight_admits", "midflight_evicts", "mixed_length_groups",
                        "reuse_with_shorter_prompt", "decode_steps_with_holes"):
                check(cov[key] > 0, f"{label}/{name}: exercised {key} ({cov[key]})")
        if name == "static":
            for key in ("mixed_length_groups", "reuse_with_shorter_prompt"):
                check(cov[key] > 0, f"{label}/{name}: exercised {key} ({cov[key]})")
        del sched
        torch.cuda.empty_cache()
    del REF
    torch.cuda.empty_cache()
    return out


# =============================================================================
# Targeted checks
# =============================================================================

@torch.no_grad()
def test_hf(model, corpus):
    print("\n[E0a] logits vs Hugging Face GPT-2", flush=True)
    tok = GPT2Tokenizer.from_pretrained("gpt2")
    hf = GPT2LMHeadModel.from_pretrained("gpt2").to(DEV).eval()
    prompts = {"post1_prompt": tok.encode("Hello, I'm a language model,"), "book_512": corpus[1000:1512]}
    eng = Engine(model, n_slots=2)
    poison(eng)
    group = eng.prefill([1, 0], list(prompts.values()))      # one right-padded group, last positions only
    res = {}
    for i, (name, p) in enumerate(prompts.items()):
        ref = hf(t([p])).logits[0]
        mine, _ = model(t([p]))
        mine = mine[0]
        # post 1's check: every position of its own forward
        res[f"post1_forward_{name}_all_positions"] = (mine - ref).abs().max().item()
        res[f"post1_forward_{name}_last_position"] = (mine[-1] - ref[-1]).abs().max().item()
        res[f"engine_prefill_{name}_last_position"] = (group[i] - ref[-1]).abs().max().item()
        res[f"hf_{name}_max_abs_logit"] = ref.abs().max().item()
    for k, v in res.items():
        if k == "post1_forward_post1_prompt_all_positions" or k.endswith("last_position"):
            check(v < 1e-3, f"max |logit diff| vs HF, {k}: {v:.3e}")
        else:
            print(f"  info  {k}: {v:.3e}", flush=True)
    del hf, eng
    torch.cuda.empty_cache()
    return res


@torch.no_grad()
def softmax_probe():
    """Child process only. Softmax over the last dim, every width 1..1024, with
    the input placed right before NaNs in memory and half the columns masked to
    -inf (as in attention), against a CPU softmax. A kernel that reads past its
    input returns NaN here. One JSON line per kernel; the faulty one goes last
    because it may kill the CUDA context."""
    torch.manual_seed(0)
    for name, fn, dtype, tol in (("torch_fp32", _torch_softmax, torch.float32, 1e-5),
                                 ("replacement_fp64", softmax_fp64_safe, torch.float64, 1e-12),
                                 ("torch_fp64", _torch_softmax, torch.float64, 1e-12)):
        bad, crashed = [], None
        try:
            for T in range(1, 1025):
                buf = torch.full((12 * T + 8192,), float("nan"), dtype=dtype, device=DEV)
                x = buf[:12 * T].view(12, T)
                x.copy_(torch.randn(12, T, dtype=dtype) * 5)
                if T > 3:
                    x[:, T // 2 + 1:] = float("-inf")
                ref = _torch_softmax(x.cpu().double(), dim=-1)
                err = (fn(x, dim=-1).cpu().double() - ref).abs().max().item()
                if not err <= tol:                               # NaN counts as wrong
                    bad.append(T)
        except RuntimeError as e:
            crashed = f"at width {T}: {str(e).splitlines()[0]}"
        print(json.dumps(dict(name=name, n_wrong=len(bad), wrong_sizes=bad, crashed=crashed)), flush=True)
        if crashed:
            return


def test_softmax_kernels():
    """Runs softmax_probe in a child process, so the faulty float64 kernel can
    neither crash nor corrupt this one."""
    import subprocess
    print("\n[unit] softmax kernels at every attention width (child process)", flush=True)
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "--softmax-probe"],
                       capture_output=True, text=True)
    res = {}
    for line in p.stdout.splitlines():
        if line.startswith("{"):
            d = json.loads(line)
            res[d.pop("name")] = d
    for name, d in res.items():
        print(f"  info  {name}: wrong at {d['n_wrong']} of 1024 widths {d['wrong_sizes'][:6]}"
              f"{'...' if d['n_wrong'] > 6 else ''}{', crashed ' + d['crashed'] if d['crashed'] else ''}", flush=True)
    ok = lambda k: k in res and res[k]["n_wrong"] == 0 and not res[k]["crashed"]
    check(ok("torch_fp32"), "torch.softmax fp32 (used by the engine and all experiments) is right at every width 1..1024")
    check(ok("replacement_fp64"), "fp64 replacement softmax is right at every width 1..1024")
    return res


def test_cache_bytes(model):
    print("\n[unit] cache accounting", flush=True)
    eng = Engine(model, n_slots=4)
    c = eng.cache
    check(c.bytes_per_token == 73728, f"bytes per token {c.bytes_per_token} == 2*12*768*4 = 73,728")
    check(c.reserved_bytes == 4 * 72 * 2**20, f"reserved {c.reserved_bytes} == 4 slots x 72 MiB")
    check(c.measured_alloc_bytes == c.reserved_bytes,
          f"torch.cuda.memory_allocated delta {c.measured_alloc_bytes} == reserved")
    return dict(bytes_per_token=c.bytes_per_token, reserved_bytes_4_slots=c.reserved_bytes,
                measured_alloc_bytes_4_slots=c.measured_alloc_bytes)


@torch.no_grad()
def test_prefill_group(model, corpus, label, tol):
    """Five prompts of different lengths prefilled together into scattered,
    unordered slots of a poisoned cache: logits and cached k/v must match post 1
    run on each prompt alone; the other slots must be untouched."""
    print(f"\n[unit] grouped prefill into scattered slots ({label})", flush=True)
    eng = Engine(model, n_slots=8)
    poison(eng)
    lens, slots, untouched = [5, 17, 40, 3, 64], [6, 0, 3, 7, 2], [1, 4, 5]
    prompts = [corpus[2000 + 100 * i:2000 + 100 * i + L] for i, L in enumerate(lens)]
    keep = eng.cache.K[:, untouched].clone(), eng.cache.V[:, untouched].clone()
    logits = eng.prefill(slots, prompts)
    dl = dk = 0.0
    first_ok = prompt_ok = True
    for i, (p, s) in enumerate(zip(prompts, slots)):
        ref, kvs = model(t([p]))
        dl = max(dl, (logits[i] - ref[0, -1]).abs().max().item())
        for l, (k, v) in enumerate(kvs):
            dk = max(dk, (eng.cache.K[l, s, :, :len(p)] - k[0]).abs().max().item(),
                     (eng.cache.V[l, s, :, :len(p)] - v[0]).abs().max().item())
        first_ok &= eng.tokens[s, len(p)].item() == ref[0, -1].argmax().item()
        prompt_ok &= eng.tokens[s, :len(p)].tolist() == p
    check(dl < tol, f"{label}: last-token logits vs post 1 alone, max diff {dl:.3e}")
    check(dk < tol, f"{label}: cached k/v vs post 1's cache, max diff {dk:.3e}")
    check(first_ok and prompt_ok, f"{label}: first token and prompt written at the right place")
    check(eng.cache.lengths[t(slots)].tolist() == lens and eng.active.tolist() == [1, 0, 1, 1, 0, 0, 1, 1],
          f"{label}: lengths and active set for exactly the admitted slots")
    check(torch.equal(eng.cache.K[:, untouched], keep[0]) and torch.equal(eng.cache.V[:, untouched], keep[1]),
          f"{label}: other slots untouched")
    return dict(max_logit_diff=dl, max_kv_diff=dk)


@torch.no_grad()
def test_decode_no_copy(model):
    """A decode step at 32 rows x 1000 columns must not copy the cache: its peak
    extra memory must stay well below one layer's K view (98 MB)."""
    print("\n[unit] decode works on views of the cache", flush=True)
    eng = Engine(model, n_slots=32)
    eng.active[:] = 1
    eng.cache.lengths[:] = 999
    eng.decode(32, 1000)                         # warm up kernels and the allocator
    eng.cache.lengths[:] = 999
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    eng.decode(32, 1000)
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - base
    view = 32 * 12 * 1000 * 64 * eng.cache.K.element_size()
    check(extra < view / 2, f"peak extra memory in one decode step {extra / 2**20:.1f} MiB "
                            f"< half of one layer's K view ({view / 2**20:.1f} MiB)")
    check(eng.cache.lengths.tolist() == [1000] * 32, "lengths advanced by one")
    del eng
    torch.cuda.empty_cache()
    return dict(peak_extra_bytes=extra, one_layer_view_bytes=view)


@torch.no_grad()
def test_handmade(model64, corpus):
    """A small schedule built to hit the risky cases, in float64 on a poisoned
    cache with a fixed-step clock (each step = 10 ms, so the schedule is exact):
      t=0      r0 (P=200,N=10), r1 (P=20,N=60), r2 (P=120,N=30) prefilled together into slots 0,1,2
      ~0.10 s  r0 finishes, slot 0 freed (a hole below r1, r2)
      0.15 s   r3 (P=30) reuses slot 0, whose stale rows hold r0's 209 tokens
      later    r4 (P=16), r5 (P=300) arrive while r1 is still decoding
    Every output must equal generate_cached in float64 exactly."""
    print("\n[unit] hand-made schedule, float64, poisoned cache", flush=True)
    spec = [(0, 0.00, 200, 10), (1, 0.00, 20, 60), (2, 0.00, 120, 30),
            (3, 0.15, 30, 25), (4, 0.45, 16, 15), (5, 0.46, 300, 20)]
    trace = [Request(rid, at, corpus[5000 + 400 * rid:5000 + 400 * rid + P], N) for rid, at, P, N in spec]
    ref = reference_tokens(model64, trace)
    REF, offsets, gaps, _ = reference_logits(model64, trace, ref)
    res = {}
    for sched in (ContinuousBatcher(model64, n_slots=4, fixed_step_s=0.01, check_lengths=True),
                  StaticBatcher(model64, B=4, fixed_step_s=0.01, check_lengths=True)):
        poison(sched.engine)
        run = sched.run(trace)
        same = {r["rid"]: r["output"] == ref[r["rid"]] for r in run["requests"]}
        check(all(same.values()), f"{sched.name}: all 6 outputs equal float64 generate_cached ({same})")
        tf = TeacherForcedCompare(REF, offsets)
        sched.run(trace, forced=ref, on_logits=tf)
        d = tf.diff.max().item()
        check(d < 1e-9, f"{sched.name}: teacher-forced max logit diff {d:.3e}")
        rec = {r["rid"]: r for r in run["requests"]}
        if sched.name == "continuous":
            first = run["steps"][0]
            check(first["kind"] == "prefill" and first["rids"] == [0, 1, 2] and first["slots"] == [0, 1, 2]
                  and len(set(first["prompt_lens"])) == 3, "r0, r1, r2 prefilled as one mixed-length group")
            check(rec[3]["slot"] == 0 and rec[0]["evict_time"] <= rec[3]["admit_time"]
                  < min(rec[1]["evict_time"], rec[2]["evict_time"]),
                  "r3 reuses r0's slot 0 (shorter prompt) while r1 and r2 decode")
            holes = [s for s in run["steps"] if s["kind"] == "decode" and s["hi"] > s["n_rows"]]
            check(len(holes) > 0, f"decode steps with a free slot inside [0, hi): {len(holes)}")
            res["continuous_slots"] = {rid: r["slot"] for rid, r in rec.items()}
            res["continuous_hole_steps"] = len(holes)
        res[sched.name] = dict(all_match=all(same.values()), tf_max_logit_diff=d)
    del REF
    return res


@torch.no_grad()
def test_poison_invariance(model, corpus):
    """fp32, deterministic clock: the same trace on a clean (zeroed) cache and on
    a cache full of garbage must give bit-identical logits at every emitted
    position. Masked columns get softmax weight exactly 0, so stale garbage
    cannot change a single bit unless it is visible."""
    print("\n[unit] stale-cache poisoning, fp32, bitwise", flush=True)
    trace = make_trace(40, rate=30.0, seed=1, corpus=corpus)
    offsets, total = {}, 0
    for r in trace:
        offsets[r.rid] = total
        total += r.max_new_tokens

    def capture(poisoned):
        sched = ContinuousBatcher(model, n_slots=8, fixed_step_s=0.01, check_lengths=True)
        if poisoned:
            poison(sched.engine, seed=7)
        OUT = torch.zeros(total, model.lm_head.weight.size(0), device=DEV)

        def hook(kind, logits, rows, rids, ks):
            if rows:
                OUT[t([offsets[r] + k for r, k in zip(rids, ks)])] = logits[t(rows)]
        run = sched.run(trace, on_logits=hook)
        return run, OUT

    a, A = capture(False)
    b, B = capture(True)
    sched_a = [(s["kind"], s["hi"], s["attn_len"], s["n_rows"]) for s in a["steps"]]
    sched_b = [(s["kind"], s["hi"], s["attn_len"], s["n_rows"]) for s in b["steps"]]
    check(sched_a == sched_b, "same schedule on both caches")
    check([r["output"] for r in a["requests"]] == [r["output"] for r in b["requests"]], "same tokens")
    equal = torch.equal(A, B)
    maxd = (A - B).abs().max().item()
    check(equal, f"bit-identical logits with a poisoned cache (max diff {maxd:.3e})")
    cov = coverage(a)
    print(f"     coverage {cov}", flush=True)
    return dict(bit_identical=equal, max_diff=maxd, coverage=cov)


# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--softmax-probe", action="store_true", help="internal: child process of test_softmax_kernels")
    args = ap.parse_args()
    if args.softmax_probe:
        softmax_probe()
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    os.makedirs(OUT, exist_ok=True)
    t_start = time.time()

    model = load_hf_weights(GPT(GPTconfig())).to(DEV).eval()
    model64 = copy.deepcopy(model).double()
    corpus = load_corpus()
    n32, rate32, n64, rate64 = (30, 12.0, 20, 20.0) if args.quick else (200, 12.0, 60, 20.0)
    R = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
             text_url=TEXT_URL, text_sha256=text_sha256(), corpus_tokens=len(corpus),
             fp32_trace=dict(n=n32, rate=rate32, seed=0, n_slots=16),
             fp64_trace=dict(n=n64, rate=rate64, seed=2, n_slots=16))

    R["softmax_kernels"] = test_softmax_kernels()
    R["hf"] = test_hf(model, corpus)
    R["cache_bytes"] = test_cache_bytes(model)
    R["prefill_group_fp64"] = test_prefill_group(model64, corpus, "fp64", 1e-9)
    R["prefill_group_fp32"] = test_prefill_group(model, corpus, "fp32", 1e-3)
    R["decode_no_copy"] = test_decode_no_copy(model)
    R["handmade_fp64"] = test_handmade(model64, corpus)
    R["poison_fp32"] = test_poison_invariance(model, corpus)

    def schedulers(m):
        return [("continuous", lambda: ContinuousBatcher(m, n_slots=16, check_lengths=True)),
                ("static", lambda: StaticBatcher(m, B=16, check_lengths=True)),
                ("batch_of_one", lambda: BatchOfOne(m, check_lengths=True))]

    # fp64 is the logic test: any real bug shows up far above 1e-9.
    R["fp64"] = run_suite("fp64", model64, make_trace(n64, rate64, seed=2, corpus=corpus),
                          schedulers(model64), tf_limit=1e-9)
    del model64
    torch.cuda.empty_cache()
    # fp32: rounding differences scale with machine epsilon. Allow at most 10x
    # what the fp64 run of the same scheduler predicts after scaling by eps32/eps64;
    # a logic bug would not shrink by 5e8 when moving to fp64.
    eps_ratio = torch.finfo(torch.float32).eps / torch.finfo(torch.float64).eps
    fp64_max = {k: v["tf_max_logit_diff"] for k, v in R["fp64"]["schedulers"].items()}
    limits = {k: 10 * eps_ratio * v for k, v in fp64_max.items()}
    R["fp32"] = run_suite("fp32", model, make_trace(n32, rate32, seed=0, corpus=corpus), schedulers(model),
                          tf_limit=limits)
    R["fp32_vs_fp64_tf_scaling"] = {
        k: dict(fp32=R["fp32"]["schedulers"][k]["tf_max_logit_diff"], fp64=fp64_max[k], eps_ratio=eps_ratio,
                fp32_over_fp64_scaled=R["fp32"]["schedulers"][k]["tf_max_logit_diff"] / (eps_ratio * fp64_max[k]))
        for k in fp64_max}
    print(f"\n[fp32 vs fp64] teacher-forced max diff, fp32 / (fp64 x eps32/eps64): "
          + ", ".join(f"{k} {v['fp32_over_fp64_scaled']:.2f}" for k, v in R["fp32_vs_fp64_tf_scaling"].items()),
          flush=True)

    R["failures"] = FAILS
    R["wall_s"] = time.time() - t_start
    path = os.path.join(OUT, "e0_quick.json" if args.quick else "e0_correctness.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(R, fh, indent=1)
    print(f"\nwrote {path}; {len(FAILS)} failure(s); {R['wall_s']:.0f} s", flush=True)
    for f in FAILS:
        print("  FAIL", f)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
