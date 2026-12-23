"""
quick_timing.py: is the engine fast enough to benchmark? (A sanity check, not E1/E2.)

    python quick_timing.py     # writes results/quick_timing.json

- one bare decode step at batch 1 and batch 32, 256 tokens of context, median of 20 after warmup
- post 1's concat-cache step (model(next_token, kvs)) at the same context, for comparison
- wall time of a 200-request continuous run, all requests available at t = 0, n_slots = 32
"""

import json
import os
import statistics
import time

import torch

from model import GPT, GPTconfig, load_hf_weights
from engine import Engine, ContinuousBatcher, time_decode_step, time_prefill, summarize
from workload import load_corpus, make_trace

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DEV = "cuda"


@torch.no_grad()
def post1_step_ms(model, prompt, n_iter=20, warmup=10):
    """Post 1's cached step at a fixed context: model(next_token, kvs) on the same kvs every time."""
    logits, kvs = model(torch.tensor([prompt], device=DEV))
    nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    times = []
    for i in range(warmup + n_iter):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits2, _ = model(nxt, kvs)
        logits2[:, -1, :].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1e3)
    return times


def main():
    model = load_hf_weights(GPT(GPTconfig())).to(DEV).eval()
    corpus = load_corpus()
    R = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__)

    eng = Engine(model, n_slots=32)
    for b in (1, 32):
        ms = time_decode_step(eng, b, 256, n_iter=20, warmup=10)
        R[f"decode_b{b}_ctx256_ms"] = dict(median=statistics.median(ms), min=min(ms), max=max(ms), all=ms)
    ms = post1_step_ms(model, corpus[:256])
    R["post1_cached_step_ctx256_ms"] = dict(median=statistics.median(ms), min=min(ms), max=max(ms), all=ms)
    ms = time_prefill(eng, group=8, prompt_len=96)
    R["prefill_g8_p96_ms"] = dict(median=statistics.median(ms), all=ms)
    del eng
    torch.cuda.empty_cache()

    sched = ContinuousBatcher(model, n_slots=32)
    sched.run(make_trace(8, None, seed=99, corpus=corpus))          # warmup
    trace = make_trace(200, None, seed=0, corpus=corpus)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    run = sched.run(trace)
    wall = time.perf_counter() - t0
    s = summarize(run)
    R["continuous_200_saturation"] = dict(wall_s=wall, virtual_clock_s=run["steps"][-1]["t_end"], **s)

    for k, v in R.items():
        print(k, v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "all"})
    os.makedirs("results", exist_ok=True)
    with open("results/quick_timing.json", "w", encoding="utf-8") as fh:
        json.dump(R, fh, indent=1)


if __name__ == "__main__":
    main()
