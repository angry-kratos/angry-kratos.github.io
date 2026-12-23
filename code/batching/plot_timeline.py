"""
plot_timeline.py: the slot-timeline figure, from results/timeline/timeline.json only.

    python plot_timeline.py            # posts/2026-12-batching/figures/fig-timeline.{png,svg}
    python plot_timeline.py --widget   # also inline the JSON into posts/2026-12-batching/widgets/slot-timeline.js

The house style comes from code/training-memory/figure_style.py, loaded by path.
"""

import argparse
import importlib.util
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
DATA = HERE / "results" / "timeline" / "timeline.json"
POST = REPO / "posts" / "2026-12-batching"

_spec = importlib.util.spec_from_file_location("tm_figure_style", HERE.parent / "training-memory" / "figure_style.py")
fs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fs)
plt = fs.plt
from matplotlib.patches import Patch, Rectangle   # noqa: E402  (after the style module picked the backend)

ACCENT = {"static": "#eb6834", "continuous": "#2a78d6"}
TITLE = {"static": "Static batching (B = 8)", "continuous": "Continuous batching (8 slots)"}
REQ = ["#1f9e89", "#b8860b", "#d0638f", "#4f8f3a", "#7b52c7"]   # cycled by request id, same as the widget
MUTE = "#7a776f"
MIN_PREFILL_S = 0.03     # prefill takes a few ms; draw it at least this wide so it shows


def waiting_steps(d, k):
    ev = []
    for i, r in enumerate(d["sched"][k]["r"]):
        ev += [(d["req"][i][0], 1), (r[1], -1)]
    ev.sort()
    t, w, n = [0.0], [0], 0
    for s, dw in ev:
        n += dw
        t.append(s)
        w.append(n)
    return np.array(t), np.array(w)


def draw(d, out):
    keys = ["static", "continuous"]
    S = d["meta"]["n_slots"]
    t_end = np.ceil(max(r[4] for k in keys for r in d["sched"][k]["r"]) * 2) / 2
    wmax = max(waiting_steps(d, k)[1].max() for k in keys)
    with fs.style():
        fig = plt.figure(figsize=(11, 8.6))
        gs = fig.add_gridspec(5, 1, height_ratios=[1, 3.4, 0.55, 1, 3.4], hspace=0.08)
        axq0 = fig.add_subplot(gs[0])
        axes = {}
        for p, k in enumerate(keys):
            axq = axq0 if p == 0 else fig.add_subplot(gs[3], sharex=axq0)
            ax = fig.add_subplot(gs[1 if p == 0 else 4], sharex=axq0)
            axes[k] = (axq, ax)
            s = d["sched"][k]["summary"]
            axq.set_title(TITLE[k], loc="left", color=ACCENT[k], fontweight="bold", fontsize=13)
            axq.set_title(f"mean time to first token {_fmt_t(s['ttft_mean'])} · last request done at {s['end_s']:.1f} s",
                          loc="right", fontsize=10.5)
            # queue strip
            t, w = waiting_steps(d, k)
            t, w = np.append(t, t_end), np.append(w, w[-1])
            axq.fill_between(t, w, step="post", color=MUTE, alpha=0.3, linewidth=0, path_effects=[])
            axq.step(t, w, where="post", color=MUTE, linewidth=1.5)
            for i, q in enumerate(d["req"]):
                axq.plot([q[0], q[0]], [-0.16 * wmax, -0.02 * wmax], color=REQ[i % 5], linewidth=1.4, path_effects=[])
            axq.set_ylim(-0.18 * wmax, wmax * 1.08)
            axq.set_yticks([0, wmax])
            axq.set_ylabel("waiting", fontsize=10.5, rotation=0, ha="right", va="center")
            axq.tick_params(axis="x", labelbottom=False, length=0)
            for side in ("top", "right"):
                axq.spines[side].set_visible(False)
            # slots
            for i, r in enumerate(d["sched"][k]["r"]):
                slot, adm, first, last, evict = r
                c = REQ[i % 5]
                pre = max(first - adm, MIN_PREFILL_S)
                y = slot - 0.39
                ax.add_patch(Rectangle((adm + pre, y), max(last - adm - pre, 0.001), 0.78, facecolor=c,
                                       edgecolor="none"))
                if evict - last > 1e-6:
                    ax.add_patch(Rectangle((last, y + 0.03), evict - last, 0.72, facecolor=(*_rgb(c), 0.22),
                                           edgecolor=c, hatch="////", linewidth=0.8, linestyle="--"))
                ax.add_patch(Rectangle((adm, y), pre, 0.78, facecolor=fs.INK, edgecolor="none"))
                if last - adm > 0.32:
                    ax.text(adm + pre + 0.04, slot + 0.02, str(i), color="white", fontsize=8.5, fontweight="bold",
                            va="center", ha="left", path_effects=[])
            ax.set_ylim(S - 0.5, -0.5)
            ax.set_yticks(range(S))
            ax.set_ylabel("slot", fontsize=11)
            ax.grid(axis="x", color=fs.GRID, linewidth=1)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if p == 0:
                ax.tick_params(axis="x", labelbottom=False)
        axes["continuous"][1].set_xlabel("time on the engine's clock (s)")
        axq0.set_xlim(0, t_end)
        axq0.set_xticks(np.arange(0, t_end + 1e-9, 1))
        handles = [
            Patch(facecolor=REQ[0], edgecolor="none", label="decoding (colour and number tell requests apart)"),
            Patch(facecolor=fs.INK, edgecolor="none", label="prefill (a few ms, drawn wider)"),
            Patch(facecolor=(*_rgb(REQ[0]), 0.22), edgecolor=REQ[0], hatch="////", linestyle="--",
                  label="finished, row still computed until the batch ends"),
            Patch(facecolor=fs.PAPER, edgecolor=fs.GRID, label="empty slot"),
            Patch(facecolor=MUTE, alpha=0.3, edgecolor=MUTE, label="requests waiting for a slot (count)"),
        ]
        fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9.5, frameon=False,
                   bbox_to_anchor=(0.5, -0.04))
        m = d["meta"]
        fig.suptitle(f"The same {m['n_requests']} requests, two schedulers, {S} cache slots\n"
                     f"Poisson arrivals at {m['rate']:g} requests/s, seed {m['seed']}, measured on one A40 (GPT-2 small, fp32)",
                     y=0.985, fontsize=13)
        fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.11)
        fs.save(fig, out, "fig-timeline")
        plt.close(fig)


def _fmt_t(x):
    return f"{x * 1e3:.1f} ms" if x < 0.1 else f"{x:.2f} s"


def _rgb(hexc):
    h = hexc.lstrip("#")
    return tuple(int(h[j:j + 2], 16) / 255 for j in (0, 2, 4))


def inline_widget(d):
    js = POST / "widgets" / "slot-timeline.js"
    src = js.read_text(encoding="utf-8")
    new, n = re.subn(r"/\*DATA\*/.*?/\*END DATA\*/",
                     lambda _: "/*DATA*/const D = " + json.dumps(d, separators=(",", ":")) + ";/*END DATA*/",
                     src, count=1, flags=re.S)
    assert n == 1, "data marker not found in slot-timeline.js"
    js.write_text(new, encoding="utf-8")
    print("inlined", DATA.name, "into", js)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widget", action="store_true")
    args = ap.parse_args()
    d = json.loads(DATA.read_text(encoding="utf-8"))
    draw(d, POST / "figures")
    print("wrote", POST / "figures" / "fig-timeline.png")
    if args.widget:
        inline_widget(d)


if __name__ == "__main__":
    main()
