"""
bench_step.py: E1, what one step costs.

    python bench_step.py                 # writes results/e1_step_cost.json
    python bench_step.py --modes TAG     # diagnostic: 3,000 back-to-back decode steps with the CPU
                                         # each ran on (results/e1_step_modes_TAG.json); run it under
                                         # taskset to compare the two NUMA nodes

- decode step: batch {1, 2, 4, 8, 16, 32, 64} x context {64, 256, 512, 1000}
  (every row holds `context` cached tokens and attends over context + 1 columns),
  30 timed repeats after 10 warmup repeats
- prefill: group {1, 2, 4, 8, 16, 32} x prompt length {16, 96, 384},
  10 timed repeats after 3 warmup repeats
- post 1's own cached step (model(next_token, kvs), batch 1) at the same
  contexts, for reference

Every timing is bracketed by torch.cuda.synchronize() (see engine.time_decode_step).
"""

import json
import os
import sys
import statistics
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
import torch

from model import GPT, GPTconfig, load_hf_weights
from engine import Engine, time_decode_step, time_prefill
from workload import TEXT_URL, load_corpus, text_sha256
from quick_timing import post1_step_ms

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

BATCHES = (1, 2, 4, 8, 16, 32, 64)
CONTEXTS = (64, 256, 512, 1000)
GROUPS = (1, 2, 4, 8, 16, 32)
PROMPT_LENS = (16, 96, 384)


def gpu_processes():
    """Compute processes on the physical GPU we were given (nvidia-smi ignores
    CUDA_VISIBLE_DEVICES, so ask for that index)."""
    idx = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    try:
        out = subprocess.run(["nvidia-smi", "-i", idx, "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout
    except Exception as e:                      # nvidia-smi missing: say so, do not fail the run
        return [f"nvidia-smi failed: {e}"]
    return [line.strip() for line in out.splitlines() if line.strip() and str(os.getpid()) not in line]


def meta():
    """What every result file records about the setup."""
    return dict(date=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                gpu=torch.cuda.get_device_name(0), physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__,
                dtype="float32", tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                tf32_cudnn=torch.backends.cudnn.allow_tf32,
                text_url=TEXT_URL, text_sha256=text_sha256())


def stats(ms):
    return dict(median=statistics.median(ms), min=min(ms), max=max(ms),
                p90=float(np.percentile(ms, 90)), n=len(ms), all=[round(x, 4) for x in ms])


def main():
    t0 = time.time()
    R = dict(meta=meta(), other_processes_on_gpu_start=gpu_processes(),
             config=dict(decode_repeats=30, decode_warmup=10, prefill_repeats=10, prefill_warmup=3,
                         post1_repeats=30, post1_warmup=10, n_slots=max(BATCHES), T_max=1024))
    model = load_hf_weights(GPT(GPTconfig())).to("cuda").eval()
    corpus = load_corpus()
    eng = Engine(model, n_slots=max(BATCHES))

    R["decode_ms"] = {}
    for ctx in CONTEXTS:
        for b in BATCHES:
            ms = time_decode_step(eng, b, ctx, n_iter=30, warmup=10)
            R["decode_ms"][f"b{b}_ctx{ctx}"] = dict(batch=b, context=ctx, **stats(ms))
            print(f"decode b={b:3d} ctx={ctx:5d}: median {statistics.median(ms):7.3f} ms  min {min(ms):7.3f}")

    R["prefill_ms"] = {}
    for P in PROMPT_LENS:
        for g in GROUPS:
            ms = time_prefill(eng, g, P, n_iter=10, warmup=3)
            R["prefill_ms"][f"g{g}_p{P}"] = dict(group=g, prompt_len=P, tokens=g * P, **stats(ms))
            print(f"prefill g={g:3d} P={P:4d}: median {statistics.median(ms):8.3f} ms  min {min(ms):8.3f}")
    del eng
    torch.cuda.empty_cache()

    R["post1_cached_step_ms"] = {}
    for ctx in CONTEXTS:
        ms = post1_step_ms(model, corpus[:ctx], n_iter=30, warmup=10)
        R["post1_cached_step_ms"][f"ctx{ctx}"] = dict(batch=1, context=ctx, **stats(ms))
        print(f"post 1 cached step ctx={ctx:5d}: median {statistics.median(ms):7.3f} ms")

    R["other_processes_on_gpu_end"] = gpu_processes()
    R["wall_s"] = time.time() - t0
    os.makedirs("results", exist_ok=True)
    with open("results/e1_step_cost.json", "w", encoding="utf-8") as fh:
        json.dump(R, fh, indent=1)
    print(f"wrote results/e1_step_cost.json in {R['wall_s']:.0f} s")


def current_cpu():
    """CPU this thread last ran on (field 39 of /proc/thread-self/stat)."""
    with open("/proc/thread-self/stat") as fh:
        return int(fh.read().rsplit(")", 1)[1].split()[36])


def numa_node(cpu):
    return 1 if (32 <= cpu < 64 or 96 <= cpu < 128) else 0     # this server's layout (lscpu)


@torch.no_grad()
def modes(tag, n=3000, batch=32, ctx=300):
    """Do decode steps come in two speeds? Time n back-to-back bare decode steps,
    (A) alone, (B) with a prefill of 1-4 random prompts into other slots every 20
    steps, and record the CPU each step ran on."""
    model = load_hf_weights(GPT(GPTconfig())).to("cuda").eval()
    eng = Engine(model, n_slots=64)
    c = eng.cache
    g = torch.Generator().manual_seed(0)
    R = dict(meta=meta(), tag=tag, affinity=sorted(os.sched_getaffinity(0)), batch=batch, ctx=ctx, n=n)
    for variant in ("A_decode_only", "B_with_prefills"):
        eng.reset()
        eng.active[:batch] = 1
        ms, cpus = [], []
        for i in range(n + 50):
            if variant.startswith("B") and i % 20 == 0:
                k = int(torch.randint(1, 5, (1,), generator=g))
                P = int(torch.randint(16, 385, (1,), generator=g))
                eng.prefill(list(range(40, 40 + k)), torch.randint(0, 50257, (k, P), generator=g).tolist())
                eng.active[40:44] = 0
            c.lengths[:batch] = ctx
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            eng.decode(batch, ctx + 1)
            torch.cuda.synchronize()
            if i >= 50:
                ms.append((time.perf_counter() - t0) * 1e3)
                cpus.append(current_cpu())
        ms, nodes = np.array(ms), np.array([numa_node(x) for x in cpus])
        med = float(np.median(ms))
        R[variant] = dict(median=med, p95=float(np.percentile(ms, 95)), share_above_median_plus_0p3=float((ms > med + 0.3).mean()),
                          share_on_node1=float(nodes.mean()),
                          median_on_node0=float(np.median(ms[nodes == 0])) if (nodes == 0).any() else None,
                          median_on_node1=float(np.median(ms[nodes == 1])) if (nodes == 1).any() else None,
                          n_cpu_changes=int((np.diff(cpus) != 0).sum()))
        print(tag, variant, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in R[variant].items()}, flush=True)
        np.savez_compressed(f"results/raw/e1_step_modes_{tag}_{variant}.npz", ms=ms, cpu=np.array(cpus))
    with open(f"results/e1_step_modes_{tag}.json", "w", encoding="utf-8") as fh:
        json.dump(R, fh, indent=1)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--modes":
        modes(sys.argv[2])
    else:
        main()
