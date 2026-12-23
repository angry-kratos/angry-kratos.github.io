# Static vs continuous batching (post 3)

A from-scratch serving engine on post 1's KV-cache GPT-2 small: a preallocated padded
KV cache, per-step admit and evict, a static and a continuous scheduler, and a
token-for-token test against batch-of-one. The scripts behind every number and figure
in the post.

| File | What it does |
|---|---|
| `model.py` | Post 1's GPT-2 (unchanged, incl. `generate_cached`) plus `prefill_slots` / `decode_slots`, the slot-based forward passes |
| `engine.py` | `PaddedKVCache`, `Engine`, `StaticBatcher`, `ContinuousBatcher`, `BatchOfOne`, the virtual clock, per-step logs, `summarize`, bare step timers |
| `workload.py` | Deterministic traces from one seed: Poisson arrivals, lognormal prompt/output lengths, prompts cut from *Pride and Prejudice* |
| `test_equivalence.py` | E0: logits vs Hugging Face, token-for-token vs batch-of-one (fp32 and fp64), teacher-forced logit diffs, unit checks |
| `quick_timing.py` | Sanity check that the engine is fast enough to benchmark |
| `bench_step.py` | E1: decode step time by batch × context, prefill time by group × prompt length, post 1's cached step |
| `run_serving.py` | E2–E4: saturation runs, three Poisson rates, batch size and `max_wait_ms` sensitivity; per-run analysis (percentiles, prefill-stall split of the inter-token gaps, wasted work, memory, queue growth) |
| `plots.py` | All figures, from the JSON in `results/` only |
| `figure_style.py` | The house figure style (copied from `code/training-memory/`) |

```bash
pip install torch transformers matplotlib numpy
python workload.py --fetch              # download the prompt text once into data/ (not in git)
python test_equivalence.py              # E0, exits non-zero on failure
python bench_step.py                    # E1  -> results/e1_step_cost.json
python run_serving.py saturation        # E2.1 -> results/runs/sat_*.json
python run_serving.py rates             # E2.2 -> results/e2_rates.json, results/runs/rate*.json
python run_serving.py e4                # E4  -> results/runs/e4_*.json
python run_serving.py tokens            # same trace, same tokens? -> results/e2_token_check.json
python run_serving.py collect           # (no GPU) results/serving_summary.json, results/e3_memory.json
python plots.py                         # (no GPU) results/figs/*.png, *.svg

# diagnostics behind the caveats below
python run_serving.py check             # repeat of sat_continuous_B32_s2 (phase "check")
python run_serving.py diag repeat       # repeat of rate21_continuous_B32_s0 (phase "diag");
DIAG_GC_OFF=1 python run_serving.py diag gcoff                                    # ... with gc off
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python run_serving.py diag expseg # ... other allocator
python bench_step.py --modes unpinned   # 3,000 bare decode steps; also run under taskset per NUMA node
```

`run_serving.py rates` sets the three arrival rates from the saturation runs with a
fixed rule (30, 60 and 90 % of the continuous scheduler's mean saturation request
rate, rounded to whole requests per second) and records them in `results/e2_rates.json`.
A run whose JSON already exists is skipped, so a phase can be restarted.

`results/` holds the small files meant for git: `e1_step_cost.json`,
`serving_summary.json` (every configuration, mean / std / min / max over seeds),
`e3_memory.json`, and one `runs/<name>.json` per run (summary, percentiles, per-request
metrics, gap histograms, downsampled time series). `results/raw/` holds the full step
logs, every token time and the smoke-test runs (`raw/smoke/`) as `.npz` (not committed).

Figures (`results/figs/`): `step_cost` (decode step time vs batch size per context), `core`
(throughput vs p95 TPOT), `ttft` (TTFT vs arrival rate), `gaps` (inter-token gap histogram at
the middle rate, split by whether a prefill landed inside the gap), `memory` (live vs reserved
KV cache over time, seed 0, middle rate), `queue` (waiting queue over time, seed 0).

Definitions. Throughput: output tokens / (last token time - first arrival). TPOT: (last - first
token time) / (tokens - 1), per request. "Kept up": the fitted slope of queue wait against
arrival time is below 0.05 s per s (rule fixed before the runs). Memory fractions are
time-weighted over busy steps; "live" = sum of live lengths, "held" also counts finished rows a
static batch keeps computing, "dense" = live requests x longest live length.

Caveats measured along the way:
- Decode steps come in two speeds, about 5.5 ms and about 6.0 ms at 32 rows, and the share of
  slow steps changes from run to run (a repeat of `rate21_continuous_B32_s0` had 21 % slow steps
  where the original had 50 %; TPOT p50/p95 6.29/6.94 ms instead of 6.54/7.21 ms). Turning the
  garbage collector off and changing the allocator did not change it; pinning to either NUMA
  node moves a bare step by only ~0.15 ms; bare decode loops never show it. Cause unknown;
  treat ~0.25 ms of TPOT as run-to-run noise.
- `sat_continuous_B32_s2` has a ~4 s window of 7-9 ms decode steps (359 steps above 7 ms, 236 of them
  in a row); its repeat (`check_sat_continuous_B32_s2_rerun`) did not. The original is kept in the
  E2 numbers.
- 2 of 37,500 request outputs differ from the B = 32 static run of the same trace; both are
  float32 near-ties (top-1 minus top-2 logit gap 0.0 and 2.3e-5 at the diverging step).

Hand-drawn figures: put `xkcd-script.ttf` (github.com/ipython/xkcd-font) in `fonts/` next to the script.
Measured on an NVIDIA A40, PyTorch 2.5.1, fp32 with TF32 off, greedy decoding, no
`torch.compile` / CUDA graphs / fused attention; 32 slots of 1,024 tokens; 1,500 requests
per run, seeds 0, 1, 2.
