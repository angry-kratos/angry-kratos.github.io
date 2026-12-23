"""
engine.py: a small serving engine on top of the slot-based GPT-2 in model.py.

    PaddedKVCache       K and V for n_slots rows of T_max tokens, allocated once, plus per-row lengths
    Engine              the GPU side: prefill a group into slots, one decode step for every row
    StaticBatcher       take up to B waiting requests, run that batch to the end, repeat
    ContinuousBatcher   evict and admit at every step boundary
    BatchOfOne          the reference scheduler: one request at a time (n_slots = 1)
    time_decode_step, time_prefill   bare step timings, for the microbenchmark
    summarize           headline numbers from a run

A scheduler's run(trace) returns plain Python data:
    {"config": {...}, "requests": [one dict per request], "steps": [one dict per step], "memory": {...}}
All times are seconds on the virtual clock (see _Scheduler._tick).
"""

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch

from model import prefill_slots, decode_slots


@dataclass
class Request:
    rid: int
    arrival: float          # seconds on the virtual clock
    prompt: list            # token ids
    max_new_tokens: int     # stop after this many tokens (EOS is ignored)


# =============================================================================
# GPU side
# =============================================================================

class PaddedKVCache:
    """K and V for n_slots rows of T_max tokens each.

    K, V     [n_layer, n_slots, n_head, T_max, head_dim], allocated once here and
             never concatenated or reallocated afterwards.
    lengths  [n_slots] int64: row b holds live k/v in columns [0, lengths[b]).
             Columns past that hold whatever an earlier occupant left: stale,
             and never attended to."""

    def __init__(self, n_layer, n_head, head_dim, n_slots, T_max=1024,
                 dtype=torch.float32, device="cuda"):
        device = torch.device(device)
        is_cuda = device.type == "cuda"
        shape = (n_layer, n_slots, n_head, T_max, head_dim)
        before = torch.cuda.memory_allocated(device) if is_cuda else 0
        self.K = torch.zeros(shape, dtype=dtype, device=device)
        self.V = torch.zeros(shape, dtype=dtype, device=device)
        after = torch.cuda.memory_allocated(device) if is_cuda else 0
        self.lengths = torch.zeros(n_slots, dtype=torch.long, device=device)
        self.rows = torch.arange(n_slots, device=device)     # index helpers, made once
        self.cols = torch.arange(T_max, device=device)
        self.n_slots, self.T_max = n_slots, T_max
        esize = self.K.element_size()
        self.bytes_per_token = 2 * n_layer * n_head * head_dim * esize     # 73,728 in fp32
        self.reserved_bytes = 2 * self.K.numel() * esize                    # 72 MiB per slot in fp32
        self.measured_alloc_bytes = (after - before) if is_cuda else None   # should equal reserved_bytes


class Engine:
    """The model, the padded cache and a token buffer. No scheduling and no clock.

    tokens[b, j] is the token at position j of slot b's sequence: the prompt, then
    the generated tokens. The newest one, at j = lengths[b], is the next decode
    step's input (its k/v are not in the cache yet).
    active[b] = 1 means row b grows by one token at every decode step."""

    PAD = 50256   # pad id for right-padded prefill; real tokens never see it

    def __init__(self, model, n_slots, T_max=1024):
        p = next(model.parameters())
        attn = model.transformer.h[0].attn
        self.model = model
        self.device = p.device
        self.cache = PaddedKVCache(len(model.transformer.h), attn.n_head, attn.head_dim,
                                   n_slots, T_max, p.dtype, p.device)
        self.tokens = torch.zeros(n_slots, T_max + 1, dtype=torch.long, device=p.device)
        self.active = torch.zeros(n_slots, dtype=torch.long, device=p.device)

    @torch.no_grad()
    def prefill(self, slots, prompts, forced=None):
        """Prefill `prompts` (lists of token ids) into `slots` in one batched pass.
        Writes each request's first generated token at tokens[slot, len(prompt)].
        forced: optional list of full output token lists (teacher forcing); they
        are written into the token buffer and used instead of the argmax.
        Returns the logits that produce the first token, [G, vocab]."""
        P = max(len(p) for p in prompts)
        # Build every host->device tensor before launching any kernel, so the
        # copies never wait on queued GPU work.
        idx = torch.tensor([p + [self.PAD] * (P - len(p)) for p in prompts], device=self.device)
        lens = torch.tensor([len(p) for p in prompts], device=self.device)
        slots_t = torch.tensor(slots, device=self.device)
        if forced is not None:
            seqs = [p + f for p, f in zip(prompts, forced)]
            W = max(len(s) for s in seqs)
            full = torch.tensor([s + [self.PAD] * (W - len(s)) for s in seqs], device=self.device)

        logits = prefill_slots(self.model, self.cache, idx, lens, slots_t)
        if forced is None:
            self.tokens[slots_t, :P] = idx
            self.tokens[slots_t, lens] = logits.argmax(dim=-1)
        else:
            self.tokens[slots_t, :W] = full
        self.cache.lengths[slots_t] = lens
        self.active[slots_t] = 1
        return logits

    @torch.no_grad()
    def decode(self, hi, max_len, forced=False):
        """One decode step for rows [0, hi). max_len = (longest active length) + 1.
        Active rows advance by one token; inactive rows compute garbage that only
        lands in their own (free) row. Returns logits [hi, vocab]."""
        c = self.cache
        rows = c.rows[:hi]
        logits = decode_slots(self.model, c, self.tokens[rows, c.lengths[:hi]], hi, max_len)
        c.lengths[:hi] += self.active[:hi]
        if not forced:                       # with teacher forcing the next token is already in place
            self.tokens[rows, c.lengths[:hi]] = logits.argmax(dim=-1)
        return logits

    def free(self, slot):
        """Release a slot. Its k/v stay in the cache as stale data."""
        self.cache.lengths[slot] = 0
        self.active[slot] = 0

    def reset(self):
        self.cache.lengths.zero_()
        self.active.zero_()

    def read(self, slot, start, n):
        """Copy n tokens of a slot back to the CPU (a GPU->CPU sync; done at eviction)."""
        return self.tokens[slot, start:start + n].tolist()


# =============================================================================
# Schedulers
# =============================================================================

@dataclass
class _Live:
    """A request while it holds a slot."""
    req: Request
    slot: int
    admit_time: float
    token_times: list = field(default_factory=list)   # virtual time of each emitted token

    @property
    def done(self):
        return len(self.token_times) >= self.req.max_new_tokens


class _Scheduler:
    """What both schedulers share: the engine, the clock, prefill/decode steps,
    eviction, and the per-request and per-step logs.

    The clock is virtual. Each step (a prefill or a decode) is timed from the end
    of the previous step to a torch.cuda.synchronize() after it, so all host work
    between steps (admit, evict, bookkeeping) is counted too. When nothing is
    running and nothing is waiting, the clock jumps to the next arrival.
    fixed_step_s replaces the measured time with a constant, which makes the
    schedule deterministic (for tests only).
    check_lengths compares the GPU lengths and active flags with their CPU
    mirrors after every step (a GPU->CPU sync; for tests only)."""

    name = "base"

    def __init__(self, model, n_slots, T_max=1024, fixed_step_s=None, check_lengths=False):
        self.engine = Engine(model, n_slots, T_max)
        self.n_slots, self.T_max = n_slots, T_max
        self.fixed_step_s = fixed_step_s
        self.check_lengths = check_lengths
        self.is_cuda = self.engine.device.type == "cuda"

    # ---- one run ------------------------------------------------------------
    @torch.no_grad()
    def run(self, trace, forced=None, on_logits=None):
        """Serve every request in `trace` (a list of Request).
        forced: {rid: list of output tokens} for teacher forcing (tests).
        on_logits(kind, logits, rows, rids, ks): called after each step's forward,
        before the sync; row rows[i] of logits produces token ks[i] of request
        rids[i] (tests)."""
        for r in trace:
            if not (1 <= len(r.prompt) and 1 <= r.max_new_tokens
                    and len(r.prompt) + r.max_new_tokens <= self.T_max):
                raise ValueError(f"request {r.rid} does not fit in T_max={self.T_max}")
        self.engine.reset()
        self.forced, self.on_logits = forced, on_logits
        self.pending = deque(sorted(trace, key=lambda r: (r.arrival, r.rid)))
        self.waiting = deque()
        self.slot_of = [None] * self.n_slots    # the _Live in each slot
        self.len_cpu = [0] * self.n_slots       # CPU mirror of cache.lengths: scheduling never reads the GPU
        self.growing = [False] * self.n_slots   # CPU mirror of engine.active
        self.records, self.steps = [], []
        self.clock = 0.0
        self._mark = time.perf_counter()
        self._loop()
        c = self.engine.cache
        return {
            "config": dict(scheduler=self.name, n_slots=self.n_slots, T_max=self.T_max,
                           dtype=str(c.K.dtype), fixed_step_s=self.fixed_step_s,
                           n_requests=len(trace), teacher_forced=forced is not None,
                           torch=torch.__version__,
                           gpu=torch.cuda.get_device_name(self.engine.device) if self.is_cuda else "cpu",
                           **self._extra_config()),
            "requests": sorted(self.records, key=lambda d: d["rid"]),
            "steps": self.steps,
            "memory": dict(reserved_bytes=c.reserved_bytes,
                           measured_alloc_bytes=c.measured_alloc_bytes,
                           bytes_per_token=c.bytes_per_token),
        }

    def _extra_config(self):
        return {}

    def _loop(self):
        raise NotImplementedError

    def _on_done(self, live):
        """Called when a request emits its last token."""

    # ---- clock --------------------------------------------------------------
    def _arrivals(self):
        while self.pending and self.pending[0].arrival <= self.clock:
            self.waiting.append(self.pending.popleft())

    def _jump_to(self, t):
        self.clock = max(self.clock, t)
        self._mark = time.perf_counter()    # idle wall time is not engine time

    def _tick(self):
        if self.is_cuda:
            torch.cuda.synchronize()        # the one sync per step
        now = time.perf_counter()
        dur = now - self._mark if self.fixed_step_s is None else self.fixed_step_s
        self._mark = now
        self.clock += dur
        return dur

    # ---- slots ----------------------------------------------------------------
    def _free_slots(self):
        return [s for s in range(self.n_slots) if self.slot_of[s] is None]   # lowest index first

    def _running(self):
        return [l for l in self.slot_of if l is not None and not l.done]

    # ---- steps ----------------------------------------------------------------
    def _prefill(self, reqs):
        t_start = self.clock
        slots = self._free_slots()[:len(reqs)]
        forced = None if self.forced is None else [self.forced[r.rid] for r in reqs]
        logits = self.engine.prefill(slots, [r.prompt for r in reqs], forced)
        if self.on_logits is not None:
            self.on_logits("prefill", logits, list(range(len(reqs))), [r.rid for r in reqs], [0] * len(reqs))
        dur = self._tick()
        lives = []
        for r, s in zip(reqs, slots):
            live = _Live(r, s, t_start)
            self.slot_of[s], self.len_cpu[s], self.growing[s] = live, len(r.prompt), True
            lives.append(live)
        P = max(len(r.prompt) for r in reqs)
        self._log("prefill", dur, lives, hi=len(reqs), attn_len=P,
                  rids=[r.rid for r in reqs], slots=slots,
                  prompt_lens=[len(r.prompt) for r in reqs], padded_tokens=len(reqs) * P)
        self._emit(lives)
        return lives

    def _decode(self):
        rows = [s for s in range(self.n_slots) if self.growing[s]]
        hi = rows[-1] + 1
        attn_len = max(self.len_cpu[s] for s in rows) + 1
        lives = [self.slot_of[s] for s in rows if not self.slot_of[s].done]
        logits = self.engine.decode(hi, attn_len, forced=self.forced is not None)
        if self.on_logits is not None:
            self.on_logits("decode", logits, [l.slot for l in lives], [l.req.rid for l in lives],
                           [len(l.token_times) for l in lives])
        dur = self._tick()
        for s in rows:
            self.len_cpu[s] += 1
        self._log("decode", dur, lives, hi=hi, attn_len=attn_len)
        self._emit(lives)

    def _emit(self, lives):
        """Each of `lives` produced one token in the step that just ended."""
        for l in lives:
            l.token_times.append(self.clock)
        for l in lives:
            if l.done:
                self._on_done(l)

    def _evict(self, live):
        r = live.req
        output = self.engine.read(live.slot, len(r.prompt), r.max_new_tokens)
        self.engine.free(live.slot)
        self.slot_of[live.slot], self.len_cpu[live.slot], self.growing[live.slot] = None, 0, False
        tt = live.token_times
        n = len(tt)
        self.records.append(dict(
            rid=r.rid, arrival=r.arrival, prompt_len=len(r.prompt), max_new_tokens=r.max_new_tokens,
            slot=live.slot, admit_time=live.admit_time,
            first_token_time=tt[0], last_token_time=tt[-1], evict_time=self.clock,
            queue_wait=live.admit_time - r.arrival,
            ttft=tt[0] - r.arrival,
            tpot=(tt[-1] - tt[0]) / (n - 1) if n > 1 else None,
            e2e=tt[-1] - r.arrival,
            token_times=list(tt), output=output))

    def _log(self, kind, dur, lives, hi, attn_len, **extra):
        """One entry per step. Lengths are after the step. "live" = requests that
        have not emitted their last token before this step; "held" also counts
        finished rows a static batch keeps computing."""
        if self.check_lengths:    # the CPU mirrors are up to date for this step by now
            assert self.engine.cache.lengths.tolist() == self.len_cpu, "lengths drifted from CPU mirror"
            assert self.engine.active.tolist() == [int(g) for g in self.growing], "active drifted"
        live_lens = [self.len_cpu[l.slot] for l in self._running()]   # called before this step's tokens are counted
        self.steps.append(dict(
            kind=kind, t_end=self.clock, dur=dur,
            n_tokens=len(lives),                         # tokens emitted by this step
            n_live=len(live_lens),                       # requests holding live cache
            hi=hi,                                       # rows computed
            n_rows=sum(self.growing[:hi]) if kind == "decode" else hi,   # rows in use among them
            attn_len=attn_len,                           # columns attended (decode) / padded prompt length (prefill)
            live_tokens=sum(live_lens), max_live_len=max(live_lens, default=0),
            held_tokens=sum(self.len_cpu[s] for s in range(self.n_slots) if self.slot_of[s] is not None),
            n_waiting=len(self.waiting),                 # queue after this step's admits (arrivals during it not yet counted)
            **extra))


class ContinuousBatcher(_Scheduler):
    """At every step boundary: evict finished requests (done right after the step
    that finished them), admit waiting requests into free slots with one batched
    prefill, then one decode step for all active slots."""

    name = "continuous"

    def _on_done(self, live):
        self._evict(live)

    def _loop(self):
        while self.pending or self.waiting or any(self.growing):
            self._arrivals()
            if not self.waiting and not any(self.growing):
                self._jump_to(self.pending[0].arrival)
                continue
            n_free = len(self._free_slots())
            if self.waiting and n_free:
                group = [self.waiting.popleft() for _ in range(min(n_free, len(self.waiting)))]
                self._prefill(group)
            if any(self.growing):
                self._decode()


class BatchOfOne(ContinuousBatcher):
    """One request at a time, first come first served, through the same engine."""

    name = "batch_of_one"

    def __init__(self, model, T_max=1024, **kw):
        super().__init__(model, n_slots=1, T_max=T_max, **kw)


class StaticBatcher(_Scheduler):
    """When idle and requests are waiting, take up to B of them in arrival order,
    prefill them together, and decode until the longest one finishes. Finished
    rows keep being computed. Nobody is admitted until the batch is done.
    max_wait_ms > 0: wait for a full batch, but no longer than that after the
    oldest waiting request arrived."""

    name = "static"

    def __init__(self, model, B, T_max=1024, max_wait_ms=0.0, **kw):
        super().__init__(model, n_slots=B, T_max=T_max, **kw)
        self.B = B
        self.max_wait_s = max_wait_ms / 1e3

    def _extra_config(self):
        return dict(B=self.B, max_wait_ms=self.max_wait_s * 1e3)

    def _loop(self):
        while self.pending or self.waiting:
            self._arrivals()
            if not self.waiting:
                self._jump_to(self.pending[0].arrival)
                continue
            missing = self.B - len(self.waiting)
            if self.max_wait_s > 0 and missing > 0:
                full_at = self.pending[missing - 1].arrival if len(self.pending) >= missing else float("inf")
                go_at = min(self.waiting[0].arrival + self.max_wait_s, full_at)
                if go_at > self.clock:
                    self._jump_to(go_at)
                    continue
            batch = [self.waiting.popleft() for _ in range(min(self.B, len(self.waiting)))]
            # finished rows keep growing until the longest request is done
            if max(len(r.prompt) for r in batch) + max(r.max_new_tokens for r in batch) > self.T_max:
                raise ValueError("static batch would run past T_max")
            lives = self._prefill(batch)
            while not all(l.done for l in lives):
                self._decode()
            for l in lives:
                self._evict(l)


# =============================================================================
# Bare step timings (for the microbenchmark)
# =============================================================================

@torch.no_grad()
def time_decode_step(engine, batch, ctx, n_iter=20, warmup=5):
    """Milliseconds of one decode step with `batch` rows, each with `ctx` cached
    tokens (so it attends over ctx + 1 columns). The lengths are reset before
    every repeat, so the context does not drift. Cache contents are whatever is
    there (values do not change the cost)."""
    c = engine.cache
    assert batch <= c.n_slots and ctx + 1 <= c.T_max
    engine.reset()
    engine.active[:batch] = 1
    times = []
    for i in range(warmup + n_iter):
        c.lengths[:batch] = ctx
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        engine.decode(batch, ctx + 1)
        torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1e3)
    engine.reset()
    return times


@torch.no_grad()
def time_prefill(engine, group, prompt_len, n_iter=5, warmup=2, seed=0):
    """Milliseconds of one batched prefill of `group` prompts of `prompt_len` tokens."""
    assert group <= engine.cache.n_slots and prompt_len < engine.cache.T_max
    g = torch.Generator().manual_seed(seed)
    prompts = torch.randint(0, 50257, (group, prompt_len), generator=g).tolist()
    slots = list(range(group))
    engine.reset()
    times = []
    for i in range(warmup + n_iter):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        engine.prefill(slots, prompts)
        torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1e3)
    engine.reset()
    return times


# =============================================================================
# Summary of one run
# =============================================================================

def summarize(run):
    """Headline numbers of a run. Throughput uses the busy span: first arrival to
    last token. Memory fractions are time-weighted by step duration."""
    reqs, steps, mem = run["requests"], run["steps"], run["memory"]
    pct = lambda xs, q: float(np.percentile(xs, q)) if len(xs) else None
    n_tokens = sum(len(r["output"]) for r in reqs)
    span = max(r["last_token_time"] for r in reqs) - min(r["arrival"] for r in reqs)
    ttft = [r["ttft"] for r in reqs]
    tpot = [r["tpot"] for r in reqs if r["tpot"] is not None]
    gaps = [b - a for r in reqs for a, b in zip(r["token_times"], r["token_times"][1:])]
    dur = np.array([s["dur"] for s in steps])
    bpt, reserved = mem["bytes_per_token"], mem["reserved_bytes"]
    live = np.array([s["live_tokens"] for s in steps]) * bpt / reserved
    dense = np.array([s["n_live"] * s["max_live_len"] for s in steps]) * bpt / reserved
    return dict(
        n_requests=len(reqs), output_tokens=n_tokens,
        span_s=span, busy_s=float(dur.sum()),
        tokens_per_s=n_tokens / span, requests_per_s=len(reqs) / span,
        ttft_p50=pct(ttft, 50), ttft_p95=pct(ttft, 95),
        tpot_p50=pct(tpot, 50), tpot_p95=pct(tpot, 95),
        gap_p50=pct(gaps, 50), gap_p95=pct(gaps, 95), gap_p99=pct(gaps, 99),
        queue_wait_p95=pct([r["queue_wait"] for r in reqs], 95),
        n_prefill_steps=sum(s["kind"] == "prefill" for s in steps),
        n_decode_steps=sum(s["kind"] == "decode" for s in steps),
        live_frac_mean=float((live * dur).sum() / dur.sum()), live_frac_peak=float(live.max()),
        dense_frac_mean=float((dense * dur).sum() / dur.sum()), dense_frac_peak=float(dense.max()),
    )
