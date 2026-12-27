"""Summary table and figure from the output of eval_time.py."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"METIS + MQI": "#666666", "Spectral multistart": "#2A9D6F", "SCT (CPU)": "#257DE0", "SCT (GPU)": "#F47230"}


def best_at(trace, t):
    return min((phi for s, phi in trace if s <= t), default=np.nan)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="results/time_n1000/time_n1000.json")
    a = p.parse_args()
    d = json.loads(Path(a.data).read_text())
    rec, budget = d["records"], d["meta"]["args"]["budget"]
    methods = list(dict.fromkeys(r["method"] for r in rec))
    spare = iter(plt.cm.tab10.colors)
    color = {m: COLORS.get(m) or next(spare) for m in methods}
    ref = {}
    for r in rec:
        k = r["family"], r["graph"]
        ref[k] = min(ref.get(k, np.inf), r["best"])
    times = np.logspace(-3, np.log10(budget), 60)
    marks = [t for t in (0.01, 0.03, 0.1, 0.3, 1, 3, 10, 60) if t <= budget]

    def excess(m, ts, family=None):  # graphs x times, in percent; nan before the first cut
        return np.array([[100 * (best_at(r["trace"], t) / ref[r["family"], r["graph"]] - 1) for t in ts]
                         for r in rec if r["method"] == m and family in (None, r["family"])])

    def mean(e):  # only where every graph has a cut
        return np.where(np.isnan(e).any(0), np.nan, np.nanmean(np.where(np.isnan(e), 0, e), 0))

    families = list(dict.fromkeys(r["family"] for r in rec))
    summary = {}
    for f in [None] + families:
        print(f"\n{f or 'all families'}: mean excess (%) at time (s); share of graphs at the best known cut at the end")
        print(" " * 36 + "".join(f"{t:>8g}" for t in marks) + "    best")
        for m in methods:
            e = excess(m, marks, f)
            hit = float((e[:, -1] < 1e-6).mean())
            summary.setdefault(f or "all", {})[m] = dict(times=marks, excess=[None if np.isnan(v) else float(v) for v in mean(e)], best_share=hit)
            print(f"{m:36s}" + "".join(f"{v:8.2f}" for v in mean(e)) + f"{100 * hit:7.0f}%")
    out = Path(a.data)
    out.with_name(out.stem + "_summary.json").write_text(json.dumps(summary, indent=1))

    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, constrained_layout=True)
    for ax, f in zip(axes.flat, [None] + families):
        for m in methods:
            ax.plot(times, mean(excess(m, times, f)), color=color[m], lw=1.8, label=m)
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=0.1)
        ax.set_ylim(bottom=0)
        ax.set_title((f or "all families").replace("_", " "), fontsize=10)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.supxlabel("wall-clock time (s)", fontsize=10)
    fig.supylabel("excess conductance (%)", fontsize=10)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=130)


if __name__ == "__main__":
    main()
