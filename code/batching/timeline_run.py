"""
timeline_run.py: one small trace through both schedulers, for the slot-timeline picture.

    python timeline_run.py --explore 4 6 8       # print headline numbers at a few rates, write nothing
    python timeline_run.py --rate 6              # write results/timeline/timeline.json

48 requests, 8 slots, seed 7: small enough to draw every request. This is the
illustrative run for the post's picture, not the benchmark (run_serving.py).
The JSON holds only what the widget and plot_timeline.py need:

    req[i]              [arrival, prompt_len, output_len]                 request i (rid = i)
    sched[name].r[i]    [slot, admit, first_token, last_token, evict]     seconds, virtual clock
    sched[name].dec     end time of every decode step, ascending
    sched[name].summary headline numbers (summarize() plus the slot-time shares below)

Tokens of request i produced by time t: 0 before first_token, otherwise
1 + (decode steps ending in (first_token, min(t, last_token)]). Every decode
step emits one token for every admitted request that is not done, so this is
exact; main() checks it against the engine's own token_times.
"""

import argparse
import bisect
import json
import os

import numpy as np
import torch

from model import GPT, GPTconfig, load_hf_weights
from engine import StaticBatcher, ContinuousBatcher, summarize
from workload import load_corpus, make_trace, text_sha256, TEXT_URL

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

N_REQ, SEED, SLOTS = 48, 7, 8
OUT = os.path.join("results", "timeline", "timeline.json")
R4 = lambda x: round(float(x), 4)          # 0.1 ms is plenty for a picture


def slot_shares(run, n_slots):
    """Slot time from the first arrival to the last eviction, split into: holding
    an unfinished request (prefill or decode), holding a finished row that is
    still computed (static only), and empty. 'empty_while_waiting' is the part of
    the empty time during which some request had arrived and had no slot."""
    reqs = run["requests"]
    t0 = min(r["arrival"] for r in reqs)
    t1 = max(r["evict_time"] for r in reqs)
    total = n_slots * (t1 - t0)
    working = sum(r["last_token_time"] - r["admit_time"] for r in reqs)
    finished = sum(r["evict_time"] - r["last_token_time"] for r in reqs)
    # sweep over events for empty-while-waiting
    ev = []
    for r in reqs:
        ev += [(r["arrival"], 0, +1), (r["admit_time"], 0, -1),      # waiting count
               (r["admit_time"], 1, +1), (r["evict_time"], 1, -1)]   # occupied slots
    ev.sort()
    waiting = occupied = 0
    prev = t0
    empty_waiting = 0.0
    for t, kind, d in ev:
        if waiting > 0:
            empty_waiting += (n_slots - occupied) * (t - prev)
        prev = t
        if kind == 0:
            waiting += d
        else:
            occupied += d
    return dict(window_s=t1 - t0, working_frac=working / total, finished_row_frac=finished / total,
                empty_frac=1 - (working + finished) / total, empty_while_waiting_frac=empty_waiting / total)


def max_waiting(run):
    ev = sorted([(r["arrival"], 1) for r in run["requests"]] + [(r["admit_time"], -1) for r in run["requests"]],
                key=lambda e: (e[0], e[1]))      # admits before arrivals at the same instant
    w = m = 0
    for _, d in ev:
        w += d
        m = max(m, w)
    return m


def headline(run, n_slots):
    s = summarize(run)
    ttft = np.array([r["ttft"] for r in run["requests"]])
    end = max(r["evict_time"] for r in run["requests"])
    return dict(ttft_mean=float(ttft.mean()), ttft_p50=s["ttft_p50"], ttft_p95=s["ttft_p95"],
                ttft_max=float(ttft.max()), tpot_p50=s["tpot_p50"], tpot_p95=s["tpot_p95"],
                end_s=end, span_s=s["span_s"], output_tokens=s["output_tokens"],
                tokens_per_s=s["tokens_per_s"], max_waiting=max_waiting(run),
                n_prefill_steps=s["n_prefill_steps"], n_decode_steps=s["n_decode_steps"],
                **slot_shares(run, n_slots))


def check_token_rule(run):
    """The widget's token-count rule must reproduce the engine's token_times."""
    dec = [s["t_end"] for s in run["steps"] if s["kind"] == "decode"]
    for r in run["requests"]:
        tt = r["token_times"]
        assert tt[0] == r["first_token_time"] and tt[-1] == r["last_token_time"]
        lo = bisect.bisect_right(dec, r["first_token_time"])
        hi = bisect.bisect_right(dec, r["last_token_time"])
        assert dec[lo:hi] == tt[1:], f"request {r['rid']}: decode steps do not match token_times"


def both(model, trace):
    static = StaticBatcher(model, B=SLOTS, max_wait_ms=0).run(trace)
    cont = ContinuousBatcher(model, n_slots=SLOTS).run(trace)
    return {"static": static, "continuous": cont}


def show(rate, runs):
    for name, run in runs.items():
        h = headline(run, SLOTS)
        print(f"rate {rate:>4} req/s  {name:<10}  TTFT mean {h['ttft_mean']:.3f} s  p95 {h['ttft_p95']:.3f} s  "
              f"max {h['ttft_max']:.3f} s  done at {h['end_s']:.2f} s  max waiting {h['max_waiting']:>2}  "
              f"slot time: working {h['working_frac']:.1%}  finished rows {h['finished_row_frac']:.1%}  "
              f"empty {h['empty_frac']:.1%} (while someone waited {h['empty_while_waiting_frac']:.1%})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--explore", type=float, nargs="*", default=None)
    ap.add_argument("--rate", type=float, default=None)
    args = ap.parse_args()

    model = load_hf_weights(GPT(GPTconfig())).to("cuda").eval()
    corpus = load_corpus()
    both(model, make_trace(16, None, seed=99, corpus=corpus))      # warmup, thrown away

    for rate in args.explore or []:
        show(rate, both(model, make_trace(N_REQ, rate, SEED, corpus)))

    if args.rate is None:
        return
    trace = make_trace(N_REQ, args.rate, SEED, corpus)
    runs = both(model, trace)
    show(args.rate, runs)
    out = dict(
        meta=dict(n_requests=N_REQ, rate=args.rate, seed=SEED, n_slots=SLOTS, static_max_wait_ms=0,
                  gpu=runs["static"]["config"]["gpu"], torch=torch.__version__,
                  text=TEXT_URL, text_sha256=text_sha256(),
                  note="Small illustrative run for the slot-timeline picture, not the benchmark. "
                       "Times are seconds on the engine's virtual clock."),
        req=[[R4(r.arrival), len(r.prompt), r.max_new_tokens] for r in trace],
        sched={},
    )
    for name, run in runs.items():
        check_token_rule(run)
        recs = run["requests"]
        assert [r["rid"] for r in recs] == list(range(N_REQ))
        out["sched"][name] = dict(
            r=[[r["slot"], R4(r["admit_time"]), R4(r["first_token_time"]),
                R4(r["last_token_time"]), R4(r["evict_time"])] for r in recs],
            dec=[R4(s["t_end"]) for s in run["steps"] if s["kind"] == "decode"],
            summary=headline(run, SLOTS),
        )
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, separators=(",", ":"))
    print("wrote", OUT, os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    main()
