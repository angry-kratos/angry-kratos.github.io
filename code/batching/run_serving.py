"""
run_serving.py: E2 (schedulers), E3 (memory) and E4 (sensitivity).

    python run_serving.py smoke        # tiny runs into results/smoke/, to check the pipeline
    python run_serving.py saturation   # E2.1: every request available at t = 0
    python run_serving.py rates        # E2.2: three Poisson rates, set from the saturation runs
    python run_serving.py e4           # E4: B in {8, 16, 64}; static with max_wait_ms in {50, 200}
    python run_serving.py tokens       # same trace, same tokens? static vs continuous, request by request
    python run_serving.py check        # repeat of one saturation run (kept apart from the E2 numbers)
    python run_serving.py collect      # no GPU: aggregate results/runs/*.json into the summary files

Each run writes
    results/runs/<name>.json   summary, percentiles, histograms, per-request metrics,
                               wasted work, memory, queue growth (small, for git)
    results/raw/<name>.npz     the full step log and every token time (large, not committed)
A run whose results/runs/<name>.json exists is skipped, so a phase can be restarted.
Static and continuous runs are interleaved (seed by seed, rate by rate) and
both are served the same trace.
"""

import glob
import hashlib
import json
import os
import sys
import time
import zlib

import numpy as np
import torch

from model import GPT, GPTconfig, load_hf_weights
from engine import ContinuousBatcher, StaticBatcher, BatchOfOne, summarize
from workload import load_corpus, make_trace
from bench_step import meta, gpu_processes

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

OUT = "results"
N_REQ, SEEDS, B = 1500, (0, 1, 2), 32
BO1_N, BO1_SEED = 300, 0
RATE_FRACS = (0.3, 0.6, 0.9)          # of the continuous scheduler's saturation request rate
E4_B = (8, 16, 64)
E4_WAITS = (50, 200)
GAP_EDGES = np.logspace(-3, 0.5, 141)     # 1 ms .. 3.16 s, 40 bins per decade
QS = (50, 90, 95, 99)
SERIES_BINS = 600
MiB = 2 ** 20


# =============================================================================
# Analysis of one run (plain numpy on the dict that Scheduler.run returns)
# =============================================================================

def pct(xs):
    xs = np.asarray(xs, dtype=float)
    if len(xs) == 0:
        return dict(n=0)
    d = {f"p{q}": float(np.percentile(xs, q)) for q in QS}
    return dict(n=int(len(xs)), mean=float(xs.mean()), max=float(xs.max()), **d)


def step_arrays(steps):
    keys = ("t_end", "dur", "n_tokens", "n_live", "hi", "n_rows", "attn_len",
            "live_tokens", "max_live_len", "held_tokens", "n_waiting")
    A = {k: np.array([s[k] for s in steps], dtype=float) for k in keys}
    A["is_prefill"] = np.array([s["kind"] == "prefill" for s in steps])
    A["padded_tokens"] = np.array([s.get("padded_tokens", 0) for s in steps], dtype=float)
    A["prompt_tokens"] = np.array([sum(s.get("prompt_lens", [])) for s in steps], dtype=float)
    return A


def gap_analysis(reqs, A):
    """Every inter-token gap, split by whether a prefill step ended inside it."""
    pf_end = A["t_end"][A["is_prefill"]]
    pf_cum = np.concatenate([[0.0], np.cumsum(A["dur"][A["is_prefill"]])])
    gaps, n_pf, pf_time = [], [], []
    for r in reqs:
        tt = np.asarray(r["token_times"])
        a, b = tt[:-1], tt[1:]
        lo = np.searchsorted(pf_end, a, "right")      # prefills that ended after token k ...
        hi = np.searchsorted(pf_end, b, "left")       # ... and before token k + 1
        gaps.append(b - a)
        n_pf.append(hi - lo)
        pf_time.append(pf_cum[hi] - pf_cum[lo])
    gaps, n_pf, pf_time = np.concatenate(gaps), np.concatenate(n_pf), np.concatenate(pf_time)
    with_pf = n_pf > 0
    out = dict(all=pct(gaps), with_prefill=pct(gaps[with_pf]), without_prefill=pct(gaps[~with_pf]),
               n_gaps=int(len(gaps)), n_with_prefill=int(with_pf.sum()),
               share_with_prefill=float(with_pf.mean()),
               share_of_gap_time_in_prefill=float(pf_time.sum() / gaps.sum()))
    for q in (90, 95, 99):            # how much of the tail has a prefill inside
        thr = np.percentile(gaps, q)
        tail = gaps > thr
        out[f"tail_above_p{q}"] = dict(threshold=float(thr), n=int(tail.sum()),
                                       share_with_prefill=float(with_pf[tail].mean()) if tail.any() else None)
    hist = dict(edges=GAP_EDGES.tolist(),
                with_prefill=np.histogram(gaps[with_pf], GAP_EDGES)[0].tolist(),
                without_prefill=np.histogram(gaps[~with_pf], GAP_EDGES)[0].tolist(),
                below=int((gaps < GAP_EDGES[0]).sum()), above=int((gaps > GAP_EDGES[-1]).sum()))
    return out, hist


def wasted_work(A):
    """Row-steps computed vs useful. In a decode step, hi rows are computed;
    n_rows of them belong to a request holding a slot; n_tokens of those still
    produce a token. Static: n_rows - n_tokens = finished rows kept computing.
    Continuous: hi - n_rows = empty holes inside the slot prefix."""
    d = ~A["is_prefill"]
    hi, rows, tok, dur = A["hi"][d], A["n_rows"][d], A["n_tokens"][d], A["dur"][d]
    p = A["is_prefill"]
    return dict(
        decode_steps=int(d.sum()), computed_row_steps=int(hi.sum()), useful_row_steps=int(tok.sum()),
        finished_row_share=float((rows - tok).sum() / hi.sum()),
        empty_hole_share=float((hi - rows).sum() / hi.sum()),
        useful_share=float(tok.sum() / hi.sum()),
        mean_live_per_decode_step=float(tok.mean()),
        mean_live_per_decode_step_time_weighted=float((tok * dur).sum() / dur.sum()),
        mean_rows_computed_per_decode_step=float(hi.mean()),
        prefill_steps=int(p.sum()), prefill_mean_group=float(A["hi"][p].mean()),
        prefill_pad_share=float(1 - A["prompt_tokens"][p].sum() / A["padded_tokens"][p].sum()),
        busy_s_prefill=float(A["dur"][p].sum()), busy_s_decode=float(dur.sum()),
        decode_step_ms=pct(dur * 1e3), prefill_step_ms=pct(A["dur"][p] * 1e3))


def sample_steps(A, t, field):
    """Value of a per-step field at times t (0 where the engine is idle)."""
    i = np.searchsorted(A["t_end"], t, "left")
    i_c = np.minimum(i, len(A["t_end"]) - 1)
    inside = (i < len(A["t_end"])) & (t >= A["t_end"][i_c] - A["dur"][i_c])
    return np.where(inside, A[field][i_c], 0.0)


def memory(A, mem, n_slots, span):
    bpt, reserved = mem["bytes_per_token"], mem["reserved_bytes"]
    dur = A["dur"]
    dense = A["n_live"] * A["max_live_len"]
    out = dict(reserved_bytes=reserved, measured_alloc_bytes=mem["measured_alloc_bytes"],
               reserved_matches_measured=mem["measured_alloc_bytes"] == reserved,
               bytes_per_token=bpt, bytes_per_slot=reserved // n_slots, n_slots=n_slots,
               busy_s=float(dur.sum()), span_s=span)
    for name, tok in (("live", A["live_tokens"]), ("held", A["held_tokens"]), ("dense", dense)):
        frac = tok * bpt / reserved
        out[name] = dict(frac_mean_busy=float((frac * dur).sum() / dur.sum()),   # time-weighted over busy steps
                         frac_mean_span=float((frac * dur).sum() / span),        # idle time counts as 0
                         frac_peak=float(frac.max()), bytes_peak=int(tok.max() * bpt),
                         bytes_mean_busy=float((tok * dur).sum() / dur.sum() * bpt))
    occ = (A["n_live"] * dur).sum()
    out["mean_live_tokens_per_live_request"] = float((A["live_tokens"] * dur).sum() / occ)
    out["mean_live_len_share_of_T_max"] = out["mean_live_tokens_per_live_request"] / 1024
    out["peak_max_live_len"] = int(A["max_live_len"].max())
    return out


def queue_growth(reqs, rate):
    arr = np.array([r["arrival"] for r in reqs])
    qw = np.array([r["queue_wait"] for r in reqs])
    ttft = np.array([r["ttft"] for r in reqs])
    order = np.argsort(arr)
    fifths = np.array_split(order, 5)
    adm = np.sort([r["admit_time"] for r in reqs])
    arr_s = np.sort(arr)
    q_at_last_arrival = int(len(arr) - np.searchsorted(adm, arr_s[-1], "right"))
    out = dict(ttft_mean_by_arrival_fifth=[float(ttft[f].mean()) for f in fifths],
               queue_wait_mean_by_arrival_fifth=[float(qw[f].mean()) for f in fifths],
               queue_len_at_last_arrival=q_at_last_arrival)
    if rate is not None:
        slope = float(np.polyfit(arr, qw, 1)[0])
        out.update(queue_wait_slope_s_per_s=slope,
                   realized_rate=float((len(arr) - 1) / (arr_s[-1] - arr_s[0])),
                   # rule fixed before any run: queue wait grows by less than 5% of elapsed trace time
                   kept_up=bool(slope < 0.05))
    return out


def series(A, reqs, mem, bins):
    """Downsampled time series for figures: bin means (and max of live) of the
    per-step values, sampled on a fine grid; queue length from arrivals and admits."""
    t_last = A["t_end"][-1]
    sub = 16
    t = (np.arange(bins * sub) + 0.5) * t_last / (bins * sub)
    bpt = mem["bytes_per_token"]
    out = dict(t_s=[round(x, 4) for x in ((np.arange(bins) + 0.5) * t_last / bins)],
               reserved_mib=mem["reserved_bytes"] / MiB)
    for name, field in (("live", "live_tokens"), ("held", "held_tokens")):
        v = sample_steps(A, t, field).reshape(bins, sub) * bpt / MiB
        out[f"{name}_mib_mean"] = [round(x, 2) for x in v.mean(1)]
        out[f"{name}_mib_max"] = [round(x, 2) for x in v.max(1)]
    A = dict(A, dense_tokens=A["n_live"] * A["max_live_len"])
    v = sample_steps(A, t, "dense_tokens").reshape(bins, sub) * bpt / MiB
    out["dense_mib_mean"] = [round(x, 2) for x in v.mean(1)]
    out["n_live_mean"] = [round(x, 2) for x in sample_steps(A, t, "n_live").reshape(bins, sub).mean(1)]
    arr = np.sort([r["arrival"] for r in reqs])
    adm = np.sort([r["admit_time"] for r in reqs])
    q = np.searchsorted(arr, t, "right") - np.searchsorted(adm, t, "right")
    out["queue_len_mean"] = [round(x, 2) for x in q.reshape(bins, sub).mean(1)]
    return out


def per_request(reqs):
    cols = {}
    for k, nd in (("rid", None), ("arrival", 6), ("prompt_len", None), ("max_new_tokens", None),
                  ("slot", None), ("admit_time", 6), ("queue_wait", 6), ("ttft", 6), ("tpot", 7), ("e2e", 6)):
        cols[k] = [r[k] if nd is None else round(r[k], nd) for r in reqs]
    return cols


def analyze(run, rate, series_bins):
    reqs, steps = run["requests"], run["steps"]
    A = step_arrays(steps)
    s = summarize(run)
    gaps, hist = gap_analysis(reqs, A)
    out = dict(
        summary=s,
        percentiles=dict(ttft=pct([r["ttft"] for r in reqs]), tpot=pct([r["tpot"] for r in reqs]),
                         e2e=pct([r["e2e"] for r in reqs]), queue_wait=pct([r["queue_wait"] for r in reqs]),
                         gap=gaps["all"]),
        gaps=gaps, gap_hist=hist, wasted=wasted_work(A),
        memory=memory(A, run["memory"], run["config"]["n_slots"], s["span_s"]),
        queue=queue_growth(reqs, rate),
        outputs_sha256=hashlib.sha256(json.dumps([r["output"] for r in reqs]).encode()).hexdigest(),
        requests=per_request(reqs))
    if rate is None:      # saturation: also the rate while the queue was non-empty
        t_q = max(r["admit_time"] for r in reqs)
        n_before = sum(t <= t_q for r in reqs for t in r["token_times"])
        out["saturated_window"] = dict(t_last_admit_s=t_q, tokens_per_s=n_before / t_q if t_q > 0 else None)
    if series_bins:
        out["series"] = series(A, reqs, run["memory"], series_bins)
    return out, A


def save_raw(path, run, A):
    tt = [r["token_times"] for r in run["requests"]]
    np.savez_compressed(
        path, **{k: v for k, v in A.items()},
        token_times=np.concatenate(tt), token_offsets=np.cumsum([0] + [len(x) for x in tt]),
        rid=np.array([r["rid"] for r in run["requests"]]),
        output_crc32=np.array([zlib.crc32(np.array(r["output"], dtype=np.int64).tobytes()) for r in run["requests"]]))


# =============================================================================
# Running
# =============================================================================

class Runner:
    def __init__(self, out=OUT):
        self.out = out
        os.makedirs(f"{out}/runs", exist_ok=True)
        os.makedirs(f"{out}/raw", exist_ok=True)
        torch.cuda.init()
        free0, total = torch.cuda.mem_get_info()
        self.gpu_mem = dict(total_bytes=total, free_before_model_bytes=free0)
        self.model = load_hf_weights(GPT(GPTconfig())).to("cuda").eval()
        torch.cuda.synchronize()
        self.gpu_mem["model_bytes"] = torch.cuda.memory_allocated()
        self.corpus = load_corpus()
        self.meta = dict(meta(), corpus_tokens=len(self.corpus))
        self.scheds = {}
        self.gpu_s = 0.0

    def sched(self, kind, n, max_wait_ms=0.0):
        key = (kind, n, max_wait_ms)
        if key not in self.scheds:
            if kind == "static":
                s = StaticBatcher(self.model, B=n, max_wait_ms=max_wait_ms)
            elif kind == "continuous":
                s = ContinuousBatcher(self.model, n_slots=n)
            else:
                s = BatchOfOne(self.model)
            s.run(make_trace(16, None, seed=99, corpus=self.corpus))     # warmup, not recorded
            self.scheds[key] = s
        return self.scheds[key]

    def drop(self, keep=()):
        for k in [k for k in self.scheds if k not in keep]:
            del self.scheds[k]
        torch.cuda.empty_cache()

    def run(self, name, kind, n_slots, n_req, rate, seed, max_wait_ms=0.0, series_bins=0, phase=""):
        path = f"{self.out}/runs/{name}.json"
        if os.path.exists(path):
            print(f"skip {name} (exists)", flush=True)
            return json.load(open(path, encoding="utf-8"))
        s = self.sched(kind, n_slots, max_wait_ms)
        trace = make_trace(n_req, rate, seed=seed, corpus=self.corpus)
        others = gpu_processes()
        torch.cuda.synchronize()
        base_alloc = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        run = s.run(trace)
        wall = time.perf_counter() - t0
        self.gpu_s += wall
        res, A = analyze(run, rate, series_bins)
        res["config"] = dict(run["config"], name=name, phase=phase, rate=rate, seed=seed, n_requests=n_req,
                             max_wait_ms=max_wait_ms, wall_s=wall)
        res["meta"] = self.meta
        res["gpu_memory"] = dict(self.gpu_mem, alloc_before_run_bytes=base_alloc,
                                 peak_alloc_bytes=torch.cuda.max_memory_allocated(),
                                 peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                                 workspace_peak_bytes=torch.cuda.max_memory_allocated() - base_alloc)
        res["other_processes_on_gpu"] = dict(before=others, after=gpu_processes())
        save_raw(f"{self.out}/raw/{name}.npz", run, A)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(res, fh, separators=(",", ":"))
        sm, g = res["summary"], res["gaps"]
        print(f"{name}: wall {wall:6.1f}s  {sm['tokens_per_s']:7.0f} tok/s  {sm['requests_per_s']:6.2f} req/s  "
              f"TTFT p50/p95 {sm['ttft_p50']:.3f}/{sm['ttft_p95']:.3f}s  TPOT p50/p95 "
              f"{sm['tpot_p50']*1e3:.2f}/{sm['tpot_p95']*1e3:.2f}ms  gap p99 {sm['gap_p99']*1e3:.1f}ms  "
              f"kept_up={res['queue'].get('kept_up')}  others={others}", flush=True)
        return res


def phase_saturation(R):
    for seed in SEEDS:
        for kind in ("static", "continuous"):
            R.run(f"sat_{kind}_B{B}_s{seed}", kind, B, N_REQ, None, seed,
                  series_bins=SERIES_BINS if seed == 0 else 0, phase="saturation")
    R.drop()
    R.run(f"sat_batch_of_one_s{BO1_SEED}", "batch_of_one", 1, BO1_N, None, BO1_SEED,
          series_bins=SERIES_BINS, phase="saturation")


def chosen_rates(out=OUT):
    """The three arrival rates: RATE_FRACS of the continuous scheduler's mean
    saturation request rate over the seeds, rounded to the nearest whole req/s.
    Written once to results/e2_rates.json and reused from there."""
    path = f"{out}/e2_rates.json"
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    sat = [json.load(open(f"{out}/runs/sat_continuous_B{B}_s{s}.json", encoding="utf-8"))["summary"]["requests_per_s"]
           for s in SEEDS]
    mean = float(np.mean(sat))
    d = dict(rule="round(frac x mean continuous saturation req/s over seeds) to whole req/s",
             continuous_saturation_req_per_s=sat, mean=mean, fracs=list(RATE_FRACS),
             exact=[f * mean for f in RATE_FRACS], rates=[float(round(f * mean)) for f in RATE_FRACS])
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(d, fh, indent=1)
    return d


def rate_tag(rate):
    return f"{rate:g}".replace(".", "p")


def phase_rates(R):
    rates = chosen_rates()["rates"]
    print("rates", rates, flush=True)
    for seed in SEEDS:
        for rate in rates:
            for kind in ("static", "continuous"):
                R.run(f"rate{rate_tag(rate)}_{kind}_B{B}_s{seed}", kind, B, N_REQ, rate, seed,
                      series_bins=SERIES_BINS if seed == 0 else 0, phase="rates")


def phase_e4(R):
    rates = chosen_rates()["rates"]
    mid = rates[1]
    R.drop()
    for b in E4_B:
        for kind in ("static", "continuous"):
            R.run(f"e4_rate{rate_tag(mid)}_{kind}_B{b}_s0", kind, b, N_REQ, mid, 0, series_bins=200, phase="e4_B")
        R.drop()
    for w in E4_WAITS:
        for rate in rates:
            R.run(f"e4_rate{rate_tag(rate)}_static_B{B}_w{w}_s0", "static", B, N_REQ, rate, 0, max_wait_ms=w,
                  series_bins=200, phase="e4_wait")
        R.drop()


@torch.no_grad()
def greedy_with_margins(model, prompt, n, flip_at=None):
    """Post 1's generate_cached loop (batch of one, concat cache), also recording
    the top-1 minus top-2 logit gap at every step. flip_at=k takes the top-2
    token at step k instead (to test whether a mismatch is that one flip)."""
    logits, kvs = model(torch.tensor([prompt], device="cuda"))
    out, gaps = [], []
    for k in range(n):
        top = torch.topk(logits[0, -1], 2)
        gaps.append(float(top.values[0] - top.values[1]))
        nxt = int(top.indices[1 if k == flip_at else 0])
        out.append(nxt)
        if k + 1 < n:
            logits, kvs = model(torch.tensor([[nxt]], device="cuda"), kvs)
    return out, np.array(gaps)


def crc(tokens):
    return zlib.crc32(np.array(tokens, dtype=np.int64).tobytes())


def phase_tokens(R, out=OUT):
    """Same trace, same tokens? Every run is compared request by request (output
    CRCs in results/raw) with the B = 32 static run of the same trace. For each
    mismatch, run post 1's batch-of-one reference, see which run agrees with it,
    and find the step where taking the reference's top-2 token reproduces the
    other run's output."""
    runs = [json.load(open(p, encoding="utf-8"))["config"] for p in sorted(glob.glob(f"{out}/runs/*.json"))]
    runs = [c for c in runs if c["scheduler"] in ("static", "continuous") and c["phase"] != "smoke"]
    raw = lambda name: np.load(f"{out}/raw/{name}.npz")
    report = dict(pairs=[], mismatches=[])
    for c in runs:
        ref_name = [r["name"] for r in runs if r["scheduler"] == "static" and r["n_slots"] == B and r["max_wait_ms"] == 0
                    and r["rate"] == c["rate"] and r["seed"] == c["seed"] and r["n_requests"] == c["n_requests"]
                    and r["phase"] in ("saturation", "rates")]
        if not ref_name or ref_name[0] == c["name"]:
            continue
        a, b = raw(ref_name[0]), raw(c["name"])
        assert (a["rid"] == b["rid"]).all()
        mm = np.nonzero(a["output_crc32"] != b["output_crc32"])[0]
        report["pairs"].append(dict(reference=ref_name[0], run=c["name"], n_requests=int(len(a["rid"])),
                                    n_mismatch=int(len(mm))))
        if len(mm) == 0:
            continue
        trace = make_trace(c["n_requests"], c["rate"], seed=c["seed"], corpus=R.corpus)
        for i in mm:
            req = trace[int(a["rid"][i])]
            ref, gaps = greedy_with_margins(R.model, req.prompt, req.max_new_tokens)
            crcs = {ref_name[0]: int(a["output_crc32"][i]), c["name"]: int(b["output_crc32"][i])}
            agrees = [k for k, v in crcs.items() if v == crc(ref)]
            m = dict(runs=list(crcs), rid=req.rid, prompt_len=len(req.prompt), max_new_tokens=req.max_new_tokens,
                     agrees_with_reference=agrees, ref_min_gap=float(gaps.min()), ref_min_gap_pos=int(gaps.argmin()),
                     ref_median_gap=float(np.median(gaps)))
            other = [k for k in crcs if k not in agrees]
            if len(other) == 1:          # which single flip reproduces the other run?
                for k in np.argsort(gaps)[:10]:
                    alt, _ = greedy_with_margins(R.model, req.prompt, req.max_new_tokens, flip_at=int(k))
                    if crc(alt) == crcs[other[0]]:
                        m.update(divergence_pos=int(k), ref_gap_at_divergence=float(gaps[k]))
                        break
            report["mismatches"].append(m)
            print(m, flush=True)
    report["total_compared"] = sum(x["n_requests"] for x in report["pairs"])
    report["total_mismatch"] = sum(x["n_mismatch"] for x in report["pairs"])
    with open(f"{out}/e2_token_check.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    print(f"{report['total_mismatch']} of {report['total_compared']} request outputs differ from the B=32 static run of the same trace")


def phase_check(R):
    """Repeat of sat_continuous_B32_s2, whose step log shows a ~4 s window of slow
    decode steps (see README). Kept apart (phase "check"): the original stays in
    the E2 numbers."""
    R.run(f"check_sat_continuous_B{B}_s2_rerun", "continuous", B, N_REQ, None, 2, phase="check")


def phase_diag(R):
    """Diagnostic for the two decode-step speeds seen in the step logs: repeat
    rate21_continuous_B32_s0 under a tag (argv[2]); DIAG_GC_OFF=1 turns Python's
    garbage collector off for the run. Kept apart (phase "diag")."""
    import gc
    tag = sys.argv[2]
    if os.environ.get("DIAG_GC_OFF") == "1":
        gc.collect(); gc.freeze(); gc.disable()
    rate = chosen_rates()["rates"][1]
    R.run(f"diag_{tag}_rate{rate_tag(rate)}_continuous_B{B}_s0", "continuous", B, N_REQ, rate, 0, phase="diag")


def phase_smoke(R):
    for kind in ("static", "continuous"):
        R.run(f"smoke_sat_{kind}", kind, 8, 60, None, 0, series_bins=50, phase="smoke")
        R.run(f"smoke_rate_{kind}", kind, 8, 60, 6.0, 0, series_bins=50, phase="smoke")
    R.run("smoke_bo1", "batch_of_one", 1, 10, None, 0, series_bins=50, phase="smoke")
    R.run("smoke_wait", "static", 8, 60, 6.0, 0, max_wait_ms=200, series_bins=50, phase="smoke")


# =============================================================================
# Aggregation (no GPU)
# =============================================================================

HEADLINE = dict(
    tokens_per_s=("summary", "tokens_per_s"), requests_per_s=("summary", "requests_per_s"),
    ttft_p50=("percentiles", "ttft", "p50"), ttft_p95=("percentiles", "ttft", "p95"),
    ttft_p99=("percentiles", "ttft", "p99"),
    tpot_p50=("percentiles", "tpot", "p50"), tpot_p95=("percentiles", "tpot", "p95"),
    tpot_p99=("percentiles", "tpot", "p99"),
    gap_p50=("percentiles", "gap", "p50"), gap_p95=("percentiles", "gap", "p95"),
    gap_p99=("percentiles", "gap", "p99"),
    e2e_p50=("percentiles", "e2e", "p50"), e2e_p95=("percentiles", "e2e", "p95"),
    queue_wait_p95=("percentiles", "queue_wait", "p95"),
    gap_share_with_prefill=("gaps", "share_with_prefill"),
    gap_p95_with_prefill=("gaps", "with_prefill", "p95"), gap_p95_without_prefill=("gaps", "without_prefill", "p95"),
    gap_p99_without_prefill=("gaps", "without_prefill", "p99"),
    gap_tail_p95_share_with_prefill=("gaps", "tail_above_p95", "share_with_prefill"),
    gap_tail_p99_share_with_prefill=("gaps", "tail_above_p99", "share_with_prefill"),
    finished_row_share=("wasted", "finished_row_share"), empty_hole_share=("wasted", "empty_hole_share"),
    useful_share=("wasted", "useful_share"), mean_live_per_decode_step=("wasted", "mean_live_per_decode_step"),
    live_frac_mean_busy=("memory", "live", "frac_mean_busy"), live_frac_mean_span=("memory", "live", "frac_mean_span"),
    live_frac_peak=("memory", "live", "frac_peak"),
    held_frac_mean_busy=("memory", "held", "frac_mean_busy"), held_frac_peak=("memory", "held", "frac_peak"),
    dense_frac_mean_busy=("memory", "dense", "frac_mean_busy"), dense_frac_peak=("memory", "dense", "frac_peak"),
    mean_live_tokens_per_live_request=("memory", "mean_live_tokens_per_live_request"),
    queue_wait_slope=("queue", "queue_wait_slope_s_per_s"),
    wall_s=("config", "wall_s"),
)


def dig(d, path):
    for k in path:
        if d is None or k not in d:
            return None
        d = d[k]
    return d


def agg(values):
    v = [x for x in values if x is not None]
    if not v:
        return None
    return dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                min=float(min(v)), max=float(max(v)), values=v)


def collect(out=OUT):
    runs = {}
    for p in sorted(glob.glob(f"{out}/runs/*.json")):
        r = json.load(open(p, encoding="utf-8"))
        runs[r["config"]["name"]] = r
    groups = {}
    for name, r in runs.items():
        c = r["config"]
        key = (c["phase"], c["scheduler"], c["n_slots"], c["rate"], c["max_wait_ms"])
        groups.setdefault(key, []).append(r)
    table = []
    for (phase, sched, n_slots, rate, wait), rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        rs = sorted(rs, key=lambda r: r["config"]["seed"])
        row = dict(phase=phase, scheduler=sched, n_slots=n_slots, rate=rate, max_wait_ms=wait,
                   seeds=[r["config"]["seed"] for r in rs], runs=[r["config"]["name"] for r in rs],
                   n_requests=rs[0]["config"]["n_requests"],
                   kept_up=[dig(r, ("queue", "kept_up")) for r in rs])
        for k, path in HEADLINE.items():
            row[k] = agg([dig(r, path) for r in rs])
        table.append(row)
    # the same trace must give the same tokens under every scheduler
    same = {}
    for name, r in runs.items():
        c = r["config"]
        if c["scheduler"] in ("static", "continuous"):
            same.setdefault((c["phase"], c["rate"], c["seed"], c["n_requests"]), {})[name] = r["outputs_sha256"]
    out_check = [dict(trace=list(k), runs=sorted(v), identical=len(set(v.values())) == 1)
                 for k, v in same.items() if len(v) > 1]
    gpu_s = sum(r["config"]["wall_s"] for r in runs.values() if r["config"]["phase"] != "smoke")
    others = sorted({p for r in runs.values() for p in r["other_processes_on_gpu"]["before"]
                     + r["other_processes_on_gpu"]["after"]})
    any_meta = next(iter(runs.values()))["meta"] if runs else {}
    summary = dict(meta=any_meta, rates=json.load(open(f"{out}/e2_rates.json")) if os.path.exists(f"{out}/e2_rates.json") else None,
                   n_slots=B, seeds=list(SEEDS), n_requests=N_REQ, batch_of_one=dict(n_requests=BO1_N, seed=BO1_SEED),
                   table=table, same_tokens_across_schedulers=out_check,
                   total_run_wall_s=gpu_s, other_processes_seen_on_gpu=others)
    with open(f"{out}/serving_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    memory_report(runs, out)
    print(f"collected {len(runs)} runs into {out}/serving_summary.json and {out}/e3_memory.json; "
          f"run wall time {gpu_s:.0f} s; outputs identical across schedulers: "
          f"{all(c['identical'] for c in out_check)} ({len(out_check)} traces)")
    return summary


def memory_report(runs, out):
    """E3: memory numbers per run, plus the 'how many slots fit on the card' estimate
    built only from measured quantities."""
    per_run = {}
    for name, r in runs.items():
        if r["config"]["phase"] in ("saturation", "rates"):
            m = r["memory"]
            per_run[name] = dict(scheduler=r["config"]["scheduler"], rate=r["config"]["rate"], seed=r["config"]["seed"],
                                 **{k: m[k] for k in ("reserved_bytes", "measured_alloc_bytes", "reserved_matches_measured",
                                                      "bytes_per_slot", "mean_live_tokens_per_live_request",
                                                      "mean_live_len_share_of_T_max", "peak_max_live_len",
                                                      "busy_s", "span_s")},
                                 live=m["live"], held=m["held"], dense=m["dense"],
                                 workspace_peak_bytes=r["gpu_memory"]["workspace_peak_bytes"])
    b32 = [r for r in runs.values() if r["config"]["phase"] in ("saturation", "rates") and r["config"]["n_slots"] == B]
    card = None
    if b32:
        g = b32[0]["gpu_memory"]
        per_slot = b32[0]["memory"]["bytes_per_slot"]
        workspace = max(r["gpu_memory"]["workspace_peak_bytes"] for r in b32)
        avail = g["free_before_model_bytes"] - g["model_bytes"] - workspace
        n_fit = int(avail // per_slot)
        lens = [r["memory"]["mean_live_tokens_per_live_request"] for r in b32]
        card = dict(
            total_bytes=g["total_bytes"], free_before_model_bytes=g["free_before_model_bytes"],
            context_and_other_bytes=g["total_bytes"] - g["free_before_model_bytes"],
            model_bytes=g["model_bytes"], workspace_peak_bytes_B32=workspace, bytes_per_slot=per_slot,
            available_for_cache_bytes=avail, slots_that_fit=n_fit,
            formula="slots = floor((free_before_model - model - peak step workspace at B=32) / bytes_per_slot)",
            mean_live_tokens_per_live_request_range=[min(lens), max(lens)],
            share_of_reservation_filled_if_all_slots_busy=[min(lens) / 1024, max(lens) / 1024],
            dense_requests_that_would_fit_at_mean_len=[int(avail // (x * b32[0]["memory"]["bytes_per_token"]))
                                                       for x in (max(lens), min(lens))],
            note="workspace measured at 32 slots; at hundreds of slots the decode logits ([hi, 50257] fp32) "
                 "and scores grow with hi, so the slot count is an upper estimate")
    with open(f"{out}/e3_memory.json", "w", encoding="utf-8") as fh:
        json.dump(dict(per_run=per_run, card=card), fh, indent=1)


def main():
    phase = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if phase == "collect":
        collect()
        return
    out = f"{OUT}/smoke" if phase == "smoke" else OUT
    R = Runner(out)
    t0 = time.time()
    {"smoke": phase_smoke, "saturation": phase_saturation, "rates": phase_rates, "e4": phase_e4,
     "tokens": phase_tokens, "check": phase_check,
     "diag": phase_diag}[phase](R)
    print(f"phase {phase} done: run wall time {R.gpu_s:.0f} s, process {time.time() - t0:.0f} s", flush=True)
    if phase in ("tokens", "diag"):
        return
    if phase != "smoke":
        collect()
    else:
        collect(out)


if __name__ == "__main__":
    main()
