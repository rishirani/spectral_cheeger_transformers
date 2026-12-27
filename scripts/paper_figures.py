"""The figures of the paper, drawn from the result files. Called by make_paper.py."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA, YELLOW, INK, MUTED = "#257de0", "#f47230", "#00b894", "#f2a600", "#191919", "#666666"
TITLES = {None: "All families", "two_blocks": "Two blocks", "many_blocks": "Many blocks", "geometric": "Geometric",
          "preferential": "Preferential attachment"}
TIMES = np.logspace(-1.5, 1, 40)


def at(record, t):
    return min((phi for s, phi in record["trace"] if s <= t), default=np.nan)


def curve(runs, method, ref, family=None, times=TIMES):
    """Mean excess (%) at the given times; nan until every graph has a cut."""
    e = np.array([[100 * (at(r, t) / ref[tuple(g)] - 1) for t in times]
                  for run in runs for (m, *g), r in run.items() if m == method and family in (None, g[0])])
    return np.where(np.isnan(e).any(0), np.nan, np.nan_to_num(e).mean(0))


def panels(n, height=1.95, **k):
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "dejavuserif", "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, n, figsize=(7.2, height), constrained_layout=True, **k)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_axisbelow(True)
    return fig, axes


def lines(ax, runs, methods, ref, title, family=None, top=12, times=TIMES):
    for method, (color, dash, label) in methods.items():
        ax.plot(times, curve(runs, method, ref, family, times), color=color, ls=dash, lw=1.6, label=label)
    ax.set_xscale("log")
    ax.set_ylim(0, top)
    ax.set_xticks([0.1, 1, 10], ["0.1", "1", "10"])
    ax.set_title(title, fontsize=8)


def finish(fig, axes, path, xlabel="wall-clock time (s)", ylabel="excess (%)"):
    axes[0].set_ylabel(ylabel)
    if xlabel:
        fig.supxlabel(xlabel, fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False, fontsize=8, handlelength=2.6)
    fig.savefig(path)
    plt.close(fig)


def draw(folder, root, forms, search, control, first, passes, radius, ref, first_ref, transfer, transfer_ref):
    # SCT and the classical solvers on test graphs of two sizes
    methods = {"SCT trained at 100, beam (GPU)": (BLUE, "-", "SCT (GPU)"), "SCT trained at 100, beam": (ORANGE, "--", "SCT (CPU)"),
               "METIS + MQI": (AQUA, "-.", "METIS"), "spectral multistart": (YELLOW, ":", "spectral multistart")}
    fig, axes = panels(4)
    for ax, (n, f, top) in zip(axes, ((1000, None, 10), (10000, None, 10), (10000, "many_blocks", 30), (10000, "geometric", 30))):
        big = n == 10000
        lines(ax, [transfer[n]], methods, transfer_ref[n], f"{TITLES[f]}, $N={n:,}$".replace(",0", "{,}0"), f, top, np.logspace(-0.5, np.log10(60), 40) if big else TIMES)
        if big:
            ax.set_xticks([1, 10, 60], ["1", "10", "60"])
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    finish(fig, axes, folder / "time.pdf")

    # the same weights at three sizes, by family
    styles = {"spectral cut": (MUTED, ":", "x", "spectral cut"), "SCT trained at 100, 10 passes": (ORANGE, "--", "^", "SCT, 10 passes"),
              "METIS + MQI": (AQUA, "-.", "s", "METIS"), "SCT trained at 100, beam (GPU)": (BLUE, "-", "o", "SCT, beam search (GPU)")}
    fig, axes = panels(5, sharey=True)
    for ax, f in zip(axes, ("two_blocks", "many_blocks", "geometric", "preferential", "roach")):
        for m, (color, dash, marker, label) in styles.items():
            y = [np.mean([100 * (r["best"] / transfer_ref[n][tuple(g)] - 1) for (k, *g), r in run.items() if k == m and g[0] == f]) for n, run in transfer.items()]
            ax.plot(list(transfer), y, color=color, ls=dash, marker=marker, ms=4, lw=1.6, label=label, clip_on=False)
        ax.set(xscale="log", ylim=(0, 100))
        ax.set_yscale("symlog", linthresh=1)
        ax.set_yticks([0, 1, 10, 100], ["0", "1", "10", "100"])
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xticks([100, 1000, 10000], ["100", "1,000", "10,000"], fontsize=7)
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title({**TITLES, "roach": "Roach", "preferential": "Pref. attachment"}[f], fontsize=8)
    finish(fig, axes, folder / "transfer.pdf", xlabel="number of nodes $N$ of the test graphs")

    # all methods at equal time on validation graphs
    methods = {"diverse beam 64": (BLUE, "-", "SCT"), "METIS": (AQUA, "-.", "METIS"), "multistart": (YELLOW, ":", "spectral multistart")}
    fig, axes = panels(4)
    for ax, f in zip(axes, (None, "two_blocks", "many_blocks", "preferential")):
        lines(ax, control.values(), methods, ref, TITLES[f], f, 20 if f == "many_blocks" else 12)
    finish(fig, axes, folder / "time_val.pdf")

    # searches: one panel per width, and the family on which chains get stuck
    kinds = {"chains": (ORANGE, "--", "parallel chains"), "beam": (AQUA, "-.", "plain beam"), "diverse beam": (BLUE, "-", "diverse beam")}
    fig, axes = panels(4)
    for ax, (w, f) in zip(axes, ((17, None), (64, None), (128, None), (64, "geometric"))):
        lines(ax, [search[1]], {f"{k} {w}": v for k, v in kinds.items()}, ref, f"{TITLES[f]}, $W={w}$", f, 14 if f else 10)
    finish(fig, axes, folder / "search.pdf")

    # quality against passes, and the radius of the perturbations
    fig, axes = panels(2, 2.1)
    at_passes = np.unique(np.logspace(np.log10(64), np.log10(passes[0]["passes"]), 30).astype(int))
    named = {"chains 64": kinds["chains"], "beam 64": kinds["beam"], "diverse beam 64": kinds["diverse beam"]}
    for m, (color, dash, label) in named.items():
        # the first cuts are starts and not passes, a difference of at most half a round
        e = [[100 * (min(phi for c, phi in r["counts"] if c <= n) / ref[r["family"], r["graph"]] - 1) for n in at_passes] for r in passes if r["method"] == m]
        axes[0].plot(at_passes, np.mean(e, 0), color=color, ls=dash, lw=1.6, label=label)
    axes[0].set(xscale="log", xlabel="network passes", ylim=(0, None))
    axes[0].set_xticks([100, 1000, 6400], ["100", "1,000", "6,400"])
    axes[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_title("(a) searches, $W=64$", fontsize=8)
    radii = sorted({float(r["method"].split()[1]) for r in radius})
    seeds = sorted({r["seed"] for r in radius})
    for kind, color, marker, dash in (("connected", BLUE, "o", "-"), ("scattered", ORANGE, "^", "--")):
        e = np.array([[np.mean([100 * (r["best"] / ref[r["family"], r["graph"]] - 1) for r in radius
                                if r["method"] == f"{kind} {rho}" and r["seed"] == s]) for rho in radii] for s in seeds])
        axes[1].errorbar(radii, e.mean(0), [e.mean(0) - e.min(0), e.max(0) - e.mean(0)], color=color, ls=dash, marker=marker, ms=4, lw=1.6,
                         elinewidth=0.8, capsize=2, label=f"{kind} flips")
    axes[1].set(xscale="log", xlabel=r"radius $\rho/N$", ylim=(0, None))
    axes[1].set_xticks(radii, [str(r) for r in radii])
    axes[1].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[1].set_title(f"(b) diverse beam, {radius[0]['passes']} passes", fontsize=8)
    axes[1].legend(frameon=False, fontsize=8)
    finish(fig, axes, folder / "passes.pdf", xlabel=None)

    # forms of attention: training, then equal time on both devices
    style = {"Modes read cut": ("full", ORANGE, "--", "(a) full attention"), "Shared modes": ("shared", BLUE, "-", "(b) masked"),
             "Modes fed back": ("carry", AQUA, "-.", "(c) modes fed back")}
    fig, axes = panels(3)
    for file, color, dash, label in style.values():
        log = json.loads((root / f"weights/sct_{file}_c16_n100_seed0.json").read_text())["log"]
        axes[0].plot([e["step"] for e in log], [e["mean_excess"] for e in log], color=color, ls=dash, lw=1.6, label=label)
    axes[0].set_ylim(0, 5)
    axes[0].set_title("$N=100$, 10 passes, no search", fontsize=8)
    axes[0].set_xlabel("training step")
    for ax, d in zip(axes[1:], ("CPU", "GPU")):
        lines(ax, [forms], {f"{k} ({d})": v[1:] for k, v in style.items()}, ref, f"$N=1{{,}}000$, chains, {d}")
        ax.set_xlabel("wall-clock time (s)")
    finish(fig, axes, folder / "forms.pdf", xlabel=None)

    # graph by graph against the control and the classical methods
    fig, axes = panels(3, 2.5)
    for ax, (m, name) in zip(axes, (("control: single-node moves", "greedy ILS"), ("METIS", "METIS"), ("multistart", "spectral multistart"))):
        for (seed, run), (color, marker) in zip(control.items(), ((BLUE, "o"), (ORANGE, "^"))):
            graphs = [g for (k, *g) in run if k == m]
            x, y = (np.array([100 * (run[(k, *g)]["best"] / ref[tuple(g)] - 1) for g in graphs]) for k in ("diverse beam 64", m))
            ax.scatter(x, y, s=16, color=color, marker=marker, alpha=0.75, lw=0.4, edgecolor="white", label=f"search seed {seed}", clip_on=False, zorder=3)
        ax.axline((0, 0), slope=1, color=MUTED, lw=0.8)
        ax.set(xscale="symlog", yscale="symlog")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_ticks([0, 1, 3, 10], ["0", "1", "3", "10"])
            axis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set(xlim=(0, 22), ylim=(0, 22), aspect="equal", xlabel="excess of SCT (%)")
        ax.set_title(f"against {name}", fontsize=8)
    finish(fig, axes, folder / "pairs.pdf", xlabel=None, ylabel="excess of the other method (%)")

    # the first design
    methods = {"SCT (GPU)": (BLUE, "-", "SCT (GPU)"), "SCT (CPU)": (ORANGE, "--", "SCT (CPU)"), "METIS + MQI": (AQUA, "-.", "METIS"),
               "Spectral multistart": (YELLOW, ":", "spectral multistart")}
    fig, axes = panels(4)
    for ax, f in zip(axes, (None, "two_blocks", "many_blocks", "preferential")):
        lines(ax, [first], methods, first_ref, TITLES[f], f, 20 if f == "many_blocks" else 12)
    finish(fig, axes, folder / "first_design.pdf")
