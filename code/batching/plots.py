"""
plots.py: the figures, drawn from the JSON in results/ only (no GPU, no live runs).

    python plots.py        # writes results/figs/{step_cost,core,ttft,gaps,memory,queue}.{png,svg}

Every number in a title or annotation is computed here from the JSON.
"""

import glob
import json
from pathlib import Path

import numpy as np

from figure_style import style, axes, save, plt, INK, GRID

RES = Path("results")
FIGS = RES / "figs"
COL = {"static": "#eb6834", "continuous": "#2a78d6", "batch_of_one": "#7a776f"}
MARK = {"static": "s", "continuous": "o", "batch_of_one": "D"}
NAME = {"static": "Static", "continuous": "Continuous", "batch_of_one": "Batch-of-one"}
CTX_COL = ["#9fd3b9", "#5bb08a", "#2e8a62", "#155c3f"]     # one hue, light -> dark = short -> long context
GiB = 2 ** 30


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def run(name):
    return load(RES / "runs" / f"{name}.json")


def rate_tag(rate):
    return f"{rate:g}".replace(".", "p")


def rows(summary, phase, sched, n_slots=32, wait=0.0):
    out = [r for r in summary["table"] if r["phase"] == phase and r["scheduler"] == sched
           and r["n_slots"] == n_slots and r["max_wait_ms"] == wait]
    return sorted(out, key=lambda r: r["rate"] or 0)


# -----------------------------------------------------------------------------
def fig_step_cost():
    E1 = load(RES / "e1_step_cost.json")
    D = E1["decode_ms"]
    batches = sorted({v["batch"] for v in D.values()})
    ctxs = sorted({v["context"] for v in D.values()})
    with style():
        fig, ax = plt.subplots(figsize=(11, 6)); axes(ax)
        for c, col in zip(ctxs, CTX_COL):
            y = [D[f"b{b}_ctx{c}"]["median"] for b in batches]
            ax.plot(batches, y, "o-", color=col, lw=2, ms=7, label=f"{c} tokens of context")
        ends = sorted((D[f"b{batches[-1]}_ctx{c}"]["median"], c) for c in ctxs)
        groups = []                          # end labels closer than 0.3 ms share one label
        for v, c in ends:
            if groups and v - groups[-1][0] < 0.3:
                groups[-1][1].append(c)
            else:
                groups.append((v, [c]))
        for v, cs in groups:
            ax.annotate(" / ".join(map(str, cs)) + " ctx", (batches[-1], v), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=10, color=INK)
        p1 = E1["post1_cached_step_ms"]
        p1_vals = [p1[f"ctx{c}"]["median"] for c in ctxs]
        ax.plot([1] * len(ctxs), p1_vals, "x", color=INK, ms=9, mew=2,
                label="Post 1's own cached step, batch 1 (all contexts)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(batches); ax.set_xticklabels([str(b) for b in batches])
        ax.set_ylim(0, max(v["median"] for v in D.values()) * 1.15)
        r256 = D["b64_ctx256"]["median"] / D["b1_ctx256"]["median"]
        r32 = D["b32_ctx256"]["median"] / D["b1_ctx256"]["median"]
        ax.set(xlabel="Batch size (rows in the decode step)", ylabel="Decode step time, median (ms)",
               title=f"Figure 1 · Decode step time vs batch size\n"
                     f"At 256 tokens of context: batch 32 is {r32:.2f}× batch 1, batch 64 is {r256:.2f}× · "
                     f"median of {D['b1_ctx256']['n']} repeats")
        ax.legend(loc="upper left", fontsize=10, frameon=False)
        fig.tight_layout(); save(fig, FIGS, "step_cost"); plt.close(fig)


# -----------------------------------------------------------------------------
def fig_core(S):
    with style():
        fig, ax = plt.subplots(figsize=(11, 6.5)); axes(ax)
        ax.grid(axis="x", color=GRID, linewidth=1)
        for sched in ("static", "continuous"):
            pts = rows(S, "rates", sched)
            x = np.array([r["tokens_per_s"]["mean"] for r in pts])
            y = np.array([r["tpot_p95"]["mean"] for r in pts]) * 1e3
            xe = np.array([[r["tokens_per_s"]["mean"] - r["tokens_per_s"]["min"],
                            r["tokens_per_s"]["max"] - r["tokens_per_s"]["mean"]] for r in pts]).T
            ye = np.array([[r["tpot_p95"]["mean"] - r["tpot_p95"]["min"],
                            r["tpot_p95"]["max"] - r["tpot_p95"]["mean"]] for r in pts]).T * 1e3
            ax.errorbar(x, y, xerr=xe, yerr=ye, fmt=MARK[sched] + "-", color=COL[sched], lw=2, ms=9,
                        capsize=3, label=f"{NAME[sched]} · Poisson arrivals")
            # label offsets (points) chosen so the three static points, which sit close together, stay readable
            offs = {"static": [(-10, 10, "right"), (10, 10, "left"), (12, -14, "left")],
                    "continuous": [(8, 8, "left")] * 3}[sched]
            for r, xi, yi, (dx, dy, ha) in zip(pts, x, y, offs):
                over = "" if all(r["kept_up"]) else " · queue grows"
                ax.annotate(f"{r['rate']:g} req/s{over}", (xi, yi), xytext=(dx, dy), textcoords="offset points",
                            fontsize=10, color=INK, ha=ha)
            sat = rows(S, "saturation", sched)[0]
            sx, sy = sat["tokens_per_s"]["mean"], sat["tpot_p95"]["mean"] * 1e3
            ax.errorbar([sx], [sy], xerr=[[sx - sat["tokens_per_s"]["min"]], [sat["tokens_per_s"]["max"] - sx]],
                        yerr=[[sy - sat["tpot_p95"]["min"] * 1e3], [sat["tpot_p95"]["max"] * 1e3 - sy]],
                        fmt="*", color=COL[sched], ms=16, capsize=3, mec=INK, mew=0.8,
                        label=f"{NAME[sched]} · saturation (all requests at t = 0)")
            ax.annotate("saturation", (sx, sy), xytext=(8, -14), textcoords="offset points", fontsize=10, color=INK)
        bo = rows(S, "saturation", "batch_of_one", n_slots=1)[0]
        bx, by = bo["tokens_per_s"]["mean"], bo["tpot_p95"]["mean"] * 1e3
        ax.plot([bx], [by], MARK["batch_of_one"], color=COL["batch_of_one"], ms=10,
                label=f"Batch-of-one · saturation ({bo['n_requests']} requests, 1 seed)")
        ax.annotate("batch-of-one", (bx, by), xytext=(8, 6), textcoords="offset points", fontsize=10, color=INK)
        ax.set_xlim(0, None); ax.set_ylim(4, None)
        cs = rows(S, "saturation", "continuous")[0]["tokens_per_s"]["mean"]
        ss = rows(S, "saturation", "static")[0]["tokens_per_s"]["mean"]
        ax.set(xlabel="Throughput (output tokens / s, first arrival to last token)",
               ylabel="p95 time per output token (ms, axis starts at 4)",
               title=f"Figure 2 · Throughput vs p95 TPOT, static and continuous batching\n"
                     f"32 slots · 1,500 requests · mean of 3 seeds, bars = min-max · saturation: "
                     f"continuous {cs:,.0f} vs static {ss:,.0f} tokens/s")
        ax.legend(loc="lower right", fontsize=9, frameon=False)
        fig.tight_layout(); save(fig, FIGS, "core"); plt.close(fig)


# -----------------------------------------------------------------------------
def fig_ttft(S):
    with style():
        fig, ax = plt.subplots(figsize=(11, 6.5)); axes(ax)
        for sched in ("static", "continuous"):
            pts = rows(S, "rates", sched)
            x = np.array([r["rate"] for r in pts])
            for q, ls in (("p50", "-"), ("p95", "--")):
                k = f"ttft_{q}"
                y = np.array([r[k]["mean"] for r in pts])
                ye = np.array([[r[k]["mean"] - r[k]["min"], r[k]["max"] - r[k]["mean"]] for r in pts]).T
                ax.errorbar(x, y, yerr=ye, fmt=MARK[sched] + ls, color=COL[sched], lw=2, ms=8, capsize=3,
                            mfc=COL[sched] if q == "p50" else "none", label=f"{NAME[sched]} · {q} TTFT")
            sat = rows(S, "saturation", sched)[0]["requests_per_s"]["mean"]
            ax.axvline(sat, color=COL[sched], ls=":", lw=1.5)
            ax.annotate(f"{NAME[sched].lower()} capacity\n{sat:.1f} req/s", (sat, 1), xycoords=("data", "axes fraction"),
                        xytext=(4, -30), textcoords="offset points", fontsize=9, color=INK)
        bo = rows(S, "saturation", "batch_of_one", n_slots=1)[0]["requests_per_s"]["mean"]
        ax.axvline(bo, color=COL["batch_of_one"], ls=":", lw=1.5)
        ax.annotate(f"batch-of-one\ncapacity {bo:.1f} req/s", (bo, 1), xycoords=("data", "axes fraction"),
                    xytext=(4, -30), textcoords="offset points", fontsize=9, color=INK)
        ax.set_yscale("log")
        ax.set_xlim(0, None)
        ax.set(xlabel="Arrival rate (requests / s, Poisson)", ylabel="Time to first token (s, log scale)",
               title="Figure 3 · Time to first token vs arrival rate\n"
                     "32 slots · 1,500 requests · mean of 3 seeds, bars = min-max · dotted: saturation capacity")
        ax.legend(loc="center left", bbox_to_anchor=(0.06, 0.45), fontsize=9, frameon=False)
        fig.tight_layout(); save(fig, FIGS, "ttft"); plt.close(fig)


# -----------------------------------------------------------------------------
def fig_gaps(S):
    rate = S["rates"]["rates"][1]
    with style():
        fig, axs = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)
        hi_edge = []
        for ax, sched in zip(axs, ("static", "continuous")):
            axes(ax)
            names = [p.stem for p in sorted((RES / "runs").glob(f"rate{rate_tag(rate)}_{sched}_B32_s*.json"))]
            H = [run(n) for n in names]
            edges = np.array(H[0]["gap_hist"]["edges"]) * 1e3
            wo = np.sum([h["gap_hist"]["without_prefill"] for h in H], axis=0)
            wp = np.sum([h["gap_hist"]["with_prefill"] for h in H], axis=0)
            n = sum(h["gaps"]["n_gaps"] for h in H)
            # histogram outlines drawn without the hand-drawn wobble: on 140 log bins it
            # makes the SVG ~10 MB
            arts = [ax.stairs((wo + wp) / n, edges, fill=True, color=COL[sched], alpha=.25, path_effects=[],
                              label="all gaps"),
                    ax.stairs(wo / n, edges, color=COL[sched], lw=1.8, label="no prefill inside the gap")]
            if wp.sum():
                arts.append(ax.stairs(wp / n, edges, color=INK, lw=1.8, ls="--",
                                      label="a prefill step landed inside the gap"))
            for a in arts:
                a.set_sketch_params(None)
            p95 = np.mean([h["percentiles"]["gap"]["p95"] for h in H]) * 1e3
            p99 = np.mean([h["percentiles"]["gap"]["p99"] for h in H]) * 1e3
            share = sum(h["gaps"]["n_with_prefill"] for h in H) / n
            for v, lab, dx, ha in ((p95, "p95", -4, "right"), (p99, "p99", 4, "left")):
                ax.axvline(v, color=INK, ls=":", lw=1.2)
                ax.annotate(f"{lab} {v:.1f} ms", (v, 1), xycoords=("data", "axes fraction"), xytext=(dx, -14),
                            textcoords="offset points", fontsize=9, color=INK, ha=ha)
            hi_edge.append(edges[np.nonzero(wo + wp)[0].max() + 1])
            ax.set_yscale("log"); ax.set_xscale("log")
            ax.set_ylabel("Share of gaps per bin")
            ax.set_title(f"{NAME[sched]}: {n:,} gaps, {share:.1%} with a prefill inside", fontsize=11)
            ax.legend(loc="center right", fontsize=9, frameon=False)
        axs[1].set_xlabel("Inter-token gap (ms, log scale)")
        axs[1].set_xlim(3, max(hi_edge) * 1.5)
        ticks = [t for t in (3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100, 200, 500, 1000) if t <= max(hi_edge) * 1.5]
        for ax in axs:
            ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks]); ax.minorticks_off()
        fig.suptitle(f"Figure 4 · Inter-token gaps at {rate:g} req/s: the prefill stall tail\n"
                     f"32 slots · 3 seeds pooled · dotted lines: mean over seeds of each run's percentile")
        fig.tight_layout(); save(fig, FIGS, "gaps"); plt.close(fig)


# -----------------------------------------------------------------------------
def fig_memory(S):
    rate = S["rates"]["rates"][1]
    with style():
        fig, axs = plt.subplots(2, 1, figsize=(11, 7.5), sharex=False)
        for ax, sched in zip(axs, ("static", "continuous")):
            axes(ax)
            R = run(f"rate{rate_tag(rate)}_{sched}_B32_s0")
            s = R["series"]
            t = np.array(s["t_s"])
            res = s["reserved_mib"] / 1024
            ax.axhline(res, color=INK, ls="--", lw=1.5, label=f"reserved padded cache ({res:.2f} GiB)")
            ax.plot(t, np.array(s["dense_mib_mean"]) / 1024, color=INK, lw=1, alpha=.6,
                    label="dense rectangle (live requests × longest live length)")
            if sched == "static":
                ax.fill_between(t, 0, np.array(s["held_mib_mean"]) / 1024, color=COL[sched], alpha=.18,
                                path_effects=[], label="held (incl. finished rows still computed)")
            ax.fill_between(t, 0, np.array(s["live_mib_mean"]) / 1024, color=COL[sched], alpha=.6,
                            path_effects=[], label="live k/v (sum of live lengths)")
            m = R["memory"]
            ax.set_title(f"{NAME[sched]}: live k/v fills {m['live']['frac_mean_busy']:.1%} of the reservation "
                         f"on average (busy time), peak {m['live']['frac_peak']:.1%}", fontsize=11)
            ax.set_ylim(0, res * 1.6); ax.set_xlim(0, t[-1] + (t[1] - t[0]) / 2)
            ax.set_ylabel("KV cache (GiB)")
            ax.legend(loc="upper center", fontsize=8.5, frameon=False, ncol=2)
        axs[1].set_xlabel("Virtual clock (s)")
        fig.suptitle(f"Figure 5 · Live vs reserved KV cache over time at {rate:g} req/s\n"
                     f"32 slots × 1,024 tokens, fp32 · seed 0 · {len(t)} time bins (bin means)")
        fig.tight_layout(); save(fig, FIGS, "memory"); plt.close(fig)


# -----------------------------------------------------------------------------
def fig_queue(S):
    rates = S["rates"]["rates"]
    with style():
        fig, axs = plt.subplots(1, len(rates), figsize=(13, 4.8), sharey=True)
        for ax, rate in zip(axs, rates):
            axes(ax)
            for sched in ("static", "continuous"):
                s = run(f"rate{rate_tag(rate)}_{sched}_B32_s0")["series"]
                ax.plot(s["t_s"], s["queue_len_mean"], color=COL[sched], lw=2, label=NAME[sched])
            ax.set_title(f"{rate:g} req/s", fontsize=11)
            ax.set_xlabel("Virtual clock (s)")
        axs[0].set_ylabel("Requests waiting for a slot")
        axs[0].legend(loc="upper left", fontsize=9, frameon=False)
        fig.suptitle("Figure 6 · Waiting queue over time, seed 0\n"
                     "A queue that climbs until arrivals stop means the scheduler is not keeping up")
        fig.tight_layout(); save(fig, FIGS, "queue"); plt.close(fig)


def main():
    fig_step_cost()
    S = load(RES / "serving_summary.json")
    if S.get("rates"):
        fig_core(S); fig_ttft(S); fig_gaps(S); fig_memory(S); fig_queue(S)
    print("figures in", FIGS)


if __name__ == "__main__":
    main()
