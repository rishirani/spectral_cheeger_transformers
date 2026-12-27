"""Turn the result files into the tables, numbers and figure of the paper.

python scripts/make_paper.py --out <folder of the paper>   writes tables/*.tex and the figures there (see paper_figures.py).
All excesses use one reference per graph: the best cut in any result file for that graph (for the first design, in its own file).
"""
import argparse
import json
from math import comb
from pathlib import Path

import numpy as np

import paper_figures

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = {"two_blocks": "Two blocks", "many_blocks": "Many blocks", "geometric": "Geometric",
            "preferential": "Preferential attachment", "roach": "Roach"}
SCT, MOVES, NONE, PLUS = "diverse beam 64", "control: single-node moves", "control: no improvement", "SCT + moves"
NAMES = {SCT: "SCT", MOVES: "Greedy ILS", NONE: "Search only", "METIS": "METIS",
         "METIS, refine all": "METIS, every cut refined", "multistart": "Spectral multistart",
         "multistart, refine all": "Spectral multistart, every cut refined"}


def read(path):
    return {(r["method"], r["family"], r["graph"]): r for r in json.loads((ROOT / "results" / path).read_text())["records"]}


def at(record, t):
    return min((phi for s, phi in record["trace"] if s <= t), default=np.nan)


def references(*files):
    ref = {}
    for f in files:
        for (_, *g), r in f.items():
            ref[tuple(g)] = min(ref.get(tuple(g), np.inf), r["best"])
    return ref


def excess(run, method, ref, t, family=None):
    return np.array([100 * (at(r, t) / ref[g] - 1) for (m, *g), r in sorted(run.items())
                     for g in [tuple(g)] if m == method and family in (None, g[0])])


def paired(a, b):
    w, l = int((a < b - 1e-6).sum()), int((a > b + 1e-6).sum())
    n = w + l
    p = min(1, 2 * sum(comb(n, i) for i in range(max(w, l), n + 1)) / 2**n) if n else 1
    return w, len(a) - n, l, p


def table(columns, header, rows):
    return "\\begin{tabular}{" + columns + "}\\toprule\n" + header + "\\\\\\midrule\n" + "\n".join(rows) + "\\bottomrule\n\\end{tabular}%\n"


SMALL, LARGE = "SCT trained at 100", "SCT trained at 1000"
SIZES = {100: 1, 1000: 10, 10000: 60}  # seconds for each search


def transfer_tables(write, runs, ref, numbers, f2):
    """Test graphs of three sizes: transfer, the comparison with classical solvers, and the ablation of the network."""
    final = lambda n, m, fam=None: np.array([100 * (r["best"] / ref[n][tuple(g)] - 1) for (k, *g), r in sorted(runs[n].items())
                                             if k == m and fam in (None, g[0])])
    cell = lambda n, m, fam=None: f2(e.mean()) if len(e := final(n, m, fam)) else "--"
    rows = []
    for m, name in (("spectral cut", "Spectral cut"), ("METIS + MQI, time of 10 passes", "METIS, time of 10 passes"),
                    ("METIS + MQI", "METIS"), ("spectral multistart", "Spectral multistart"),
                    (f"{SMALL}, 1 pass", "SCT trained at $N=100$, 1 pass"), (f"{SMALL}, 10 passes", "SCT trained at $N=100$, 10 passes"),
                    (f"{SMALL}, beam (GPU)", "SCT trained at $N=100$, beam search (GPU)"),
                    (f"{LARGE}, 10 passes", "SCT trained at $N=1{,}000$, 10 passes"),
                    (f"{LARGE}, beam (GPU)", "SCT trained at $N=1{,}000$, beam search (GPU)")):
        rows.append(" & ".join([name, *(cell(n, m) for n in SIZES)]) + r"\\" + (r"\midrule" if m == "spectral multistart" else ""))
    write("transfer.tex", table("lccc", "Test size $N$&100&1{,}000&10{,}000", rows))
    kinds = (f"{SMALL}, 10 passes", f"{SMALL}, beam (GPU)", "METIS + MQI")
    rows = [" & ".join([name, *(cell(n, m, f) for m in kinds for n in SIZES)]) + r"\\" for f, name in FAMILIES.items()]
    write("transfer_family.tex", table("lccccccccc", r"&\multicolumn{3}{c}{SCT, 10 passes}&\multicolumn{3}{c}{SCT, beam search (GPU)}&\multicolumn{3}{c}{METIS}"
                                       r"\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}" "\nFamily" + "&100&1{,}000&10{,}000" * 3, rows))
    rows = []
    for m, name in ((f"{SMALL}, beam (GPU)", "SCT (GPU)"), (f"{SMALL}, beam", "SCT (CPU)"), ("METIS + MQI", "METIS"), ("spectral multistart", "Spectral multistart")):
        cells = []
        for n, times in ((1000, (1, 10)), (10000, (10, 60))):
            e = final(n, m)
            cuts = np.median([r["candidates"] for (k, *_), r in runs[n].items() if k == m])
            cells += [f2(excess(runs[n], m, ref[n], times[0]).mean()), f2(e.mean()), f"{100 * (e < 1e-6).mean():.0f}", f"{cuts:,.0f}".replace(",", "{,}")]
        rows.append(" & ".join([name, *cells]) + r"\\" + (r"\midrule" if "CPU" in name else ""))
    write("classical.tex", table("lcccrcccr", r"&\multicolumn{4}{c}{$N=1{,}000$}&\multicolumn{4}{c}{$N=10{,}000$}\\\cmidrule(lr){2-5}\cmidrule(lr){6-9}"
                                 "\nMethod&1\\,s&10\\,s&Best found&Cuts&10\\,s&60\\,s&Best found&Cuts", rows))
    rows = []
    for m, name in ((f"{SMALL}, beam (GPU)", "SCT (GPU)"), (f"{SMALL}, beam", "SCT (CPU)"),
                    ("control: single-node moves, beam", "Greedy single-node moves (greedy ILS)"), ("control: no improvement, beam", "Nothing (search only)")):
        rows.append(" & ".join([name, *(v for n in (1000, 10000) for v in (cell(n, m), f"{100 * (final(n, m) < 1e-6).mean():.0f}"))]) + r"\\")
    write("network.tex", table("lcccc", r"&\multicolumn{2}{c}{$N=1{,}000$, 10\,s}&\multicolumn{2}{c}{$N=10{,}000$, 60\,s}\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}"
                               "\nBranches improved by&Excess (\\%)&Best found (\\%)&Excess (\\%)&Best found (\\%)", rows))
    for n, size in ((1000, "K"), (10000, "TenK")):
        for d, tag in (("", "CPU"), (" (GPU)", "GPU")):
            sct = f"{SMALL}, beam{d}"
            numbers[f"T{size}{tag}"] = cell(n, sct)
            for key, m in (("Metis", "METIS + MQI"), ("Multi", "spectral multistart"), ("Moves", "control: single-node moves, beam"),
                           ("None", "control: no improvement, beam"), *((("Large", f"{LARGE}, beam{d}"),) if n == 1000 else ())):
                w, t, l, p = paired(final(n, sct), final(n, m))
                numbers[f"T{size}{tag}{key}"] = f"{w}/{t}/{l}"
                print(f"test graphs, N = {n}: SCT ({tag}) vs {m}: {w}/{t}/{l}, sign test p = {p:.4f}")
        for key, m in (("Metis", "METIS + MQI"), ("Multi", "spectral multistart"), ("Moves", "control: single-node moves, beam"), ("None", "control: no improvement, beam")):
            numbers[f"T{size}{key}"] = cell(n, m)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    out = Path(p.parse_args().out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    write = lambda name, text: (out / "tables" / name).write_text("% Written by scripts/make_paper.py. Do not edit.\n" + text)

    forms = read("attention_forms/attention_forms.json")
    search = {s: read(f"search/masked{'' if s == 1 else f'_seed{s}'}.json") for s in (1, 2, 3)}
    fed = {s: read(f"search/fed_back{'' if s == 1 else f'_seed{s}'}.json") for s in (1, 2, 3)}
    search[1].update(read("search/masked_chains128.json"))
    control = {s: read(f"control/control_seed{s}.json") for s in (1, 2)}
    combined = {s: read(f"control/combined_seed{s}.json") for s in (1, 2)}
    gpu = read("control/gpu_seed1.json")
    transfer = {n: read(f"transfer/n{n}_cpu.json") | read(f"transfer/n{n}_mps.json") for n in SIZES}
    tref = {n: references(run) for n, run in transfer.items()}
    passes, radius = (json.loads((ROOT / f"results/search/{f}.json").read_text())["records"] for f in ("passes", "radius"))
    fixed = {(r["method"], r["seed"], r["family"], r["graph"]): r for r in passes + radius}
    ref = references(forms, *search.values(), *fed.values(), *control.values(), *combined.values(), gpu)
    for (*_, family, graph), r in fixed.items():
        ref[family, graph] = min(ref[family, graph], r["best"])
    f2 = lambda v: "--" if np.isnan(v) else f"{v:.2f}"
    numbers = {}

    # three forms of attention
    speed = {(r["form"], r["device"]): r["median_ms"] for r in json.loads((ROOT / "results/attention_forms/speed.json").read_text())["records"]}
    rows = []
    for label, form, file in (("(a) Full attention", "Modes read cut", "full"), ("(b) Masked", "Shared modes", "shared"),
                              ("(c) Modes fed back", "Modes fed back", "carry")):
        log = json.loads((ROOT / f"weights/sct_{file}_c16_n100_seed0.json").read_text())["log"]
        n100 = min(e["mean_excess"] for e in log)
        rows.append(" & ".join([label, f2(n100), f"{speed[form, 'cpu']:,.0f}".replace(",", "{,}"), f"{speed[form, 'mps']:.0f}",
                                *(f2(excess(forms, f"{form} ({d})", ref, 10).mean()) for d in ("CPU", "GPU"))]) + r"\\")
    write("masking.tex", table("lccccc", r"&Excess (\%), $N=100$&\multicolumn{2}{c}{Time per round (ms)}&\multicolumn{2}{c}{Excess (\%), $N=1{,}000$, 10\,s}"
                               r"\\\cmidrule(lr){3-4}\cmidrule(lr){5-6}" "\nForm&10 passes, no search&CPU&GPU&CPU&GPU", rows))
    numbers["MaskSpeedCPU"] = f"{speed['Modes read cut', 'cpu'] / speed['Shared modes', 'cpu']:.0f}"
    numbers["MaskSpeedGPU"] = f"{speed['Modes read cut', 'mps'] / speed['Shared modes', 'mps']:.0f}"

    # searches
    rows = [" & ".join([label, *(f2(excess(search[1], f"{name} {w}", ref, 10).mean()) for w in (17, 64, 128))]) + r"\\"
            for label, name in (("Parallel chains", "chains"), ("Plain beam", "beam"), ("Diverse beam", "diverse beam"))]
    write("search.tex", table("lccc", "Cuts per batch $W$&17&64&128", rows))
    span = lambda v: f"{min(v):.2f}--{max(v):.2f}"
    numbers["DiverseSeeds"] = span([excess(search[s], SCT, ref, 10).mean() for s in search])
    numbers["ChainSeeds"] = span([excess(search[s], "chains 17", ref, 10).mean() for s in search])
    numbers["FedSeeds"] = span([excess(fed[s], "chains 17", ref, 10).mean() for s in fed])

    # equal time, with the controls
    both = lambda m, t, fam=None: np.concatenate([excess(control[s], m, ref, t, fam) for s in control])
    rows, by_family = [], []
    for m, name in NAMES.items():
        cuts = np.median([r["candidates"] for s in control for (k, *_), r in control[s].items() if k == m])
        if m not in (MOVES, NONE):
            rows.append(" & ".join([name, *(f2(both(m, t).mean()) for t in (0.3, 1, 3, 10)), f"{100 * (both(m, 10) < 1e-6).mean():.0f}",
                                f"{cuts:,.0f}".replace(",", "{,}")]) + r"\\" + (r"\midrule" if m == SCT else ""))
        by_family.append(" & ".join([name, *(f2(both(m, 10, f).mean()) for f in FAMILIES)]) + r"\\" + (r"\midrule" if m == NONE else ""))
    write("equal_time.tex", table("lcccccr", r"&\multicolumn{4}{c}{Excess (\%) after}&Best known&Cuts\\\cmidrule(lr){2-5}" "\nMethod&0.3\\,s&1\\,s&3\\,s&10\\,s&cut found (\\%)&proposed", rows))
    transfer_tables(write, transfer, tref, numbers, f2)
    # SCT followed by moves, on the CPU (two search seeds) and the GPU (one)
    rows = []
    for m, name in ((SCT, "SCT"), (PLUS, "SCT, then single-node moves"), (MOVES, "Greedy ILS"), ("METIS", "METIS")):
        runs = combined if m == PLUS else control
        c = np.concatenate([excess(runs[s], m, ref, 10) for s in runs])
        g = excess(gpu, m, ref, 10)
        rows.append(" & ".join([name, f2(c.mean()), f"{100 * (c < 1e-6).mean():.0f}", f2(g.mean()), f"{100 * (g < 1e-6).mean():.0f}"]) + r"\\")
        numbers[{SCT: "ValSCT", PLUS: "ValPlus", MOVES: "ValMoves", "METIS": "ValMetis"}[m] + "GPU"] = f2(g.mean())
    write("plus_moves.tex", table("lcccc", r"&\multicolumn{2}{c}{CPU run}&\multicolumn{2}{c}{GPU run}\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}"
                                  "\nMethod&Excess (\\%)&Best found (\\%)&Excess (\\%)&Best found (\\%)", rows))
    for key, a, b in (("PlusSCT", PLUS, SCT), ("PlusMoves", PLUS, MOVES), ("PlusMetis", PLUS, "METIS")):
        w, t, l, pv = paired(excess(gpu, a, ref, 10), excess(gpu, b, ref, 10))
        numbers[f"GPU{key}"] = f"{w}/{t}/{l}"
        print(f"GPU, validation: {a} vs {b}: {w}/{t}/{l}, sign test p = {pv:.3f}")
    write("equal_time_family.tex", table("lccccc", "Method&" + "&".join(f.replace("Preferential attachment", "Pref.\\ att.") for f in FAMILIES.values()), by_family))
    for key, m in (("Moves", MOVES), ("None", NONE), ("Metis", "METIS"), ("Multi", "multistart")):
        for s, tag in ((1, "A"), (2, "B")):
            w, t, l, pv = paired(excess(control[s], SCT, ref, 10), excess(control[s], m, ref, 10))
            numbers[f"Vs{key}{tag}"] = f"{w}/{t}/{l}"
            print(f"SCT vs {m}, seed {s}: {w}/{t}/{l}, sign test p = {pv:.3f}")
    # the control at the time when it has proposed as many cuts as SCT does in 10 s
    x, y = [], []
    for s in control:
        for g in ref:
            a, b = control[s][(SCT, *g)], control[s][(MOVES, *g)]
            x.append(100 * (a["best"] / ref[g] - 1))
            y.append(100 * (at(b, 10 * a["candidates"] / b["candidates"]) / ref[g] - 1))
    numbers["EqualCutsSCT"], numbers["EqualCutsMoves"] = f2(np.mean(x)), f2(np.mean(y))
    c = {m: np.median([r["candidates"] for s in control for (k, *_), r in control[s].items() if k == m]) for m in (SCT, MOVES)}
    numbers["CutRatio"] = f"{c[MOVES] / c[SCT]:.0f}"

    # the same number of passes
    for n, tag in ((640, "Few"), (1600, "Mid"), (6400, "All")):
        for m, key in ((SCT, "SCT"), (MOVES, "Moves")):
            e = [100 * (min(phi for c, phi in r["counts"] if c <= n) / ref[r["family"], r["graph"]] - 1) for r in passes if r["method"] == m]
            numbers[f"Passes{key}{tag}"] = f2(np.mean(e))

    # the first design on test graphs
    first = read("time_n1000/time_n1000.json")
    fref = references(first)
    methods = list(dict.fromkeys(k[0] for k in first))
    rows = [" & ".join([m, *(f2(excess(first, m, fref, t).mean()) for t in (0.1, 1, 10)), f"{100 * (excess(first, m, fref, 10) < 1e-6).mean():.0f}"]) + r"\\" for m in methods]
    write("first_design.tex", table("lcccc", r"&\multicolumn{3}{c}{Excess (\%) after}&Best known\\\cmidrule(lr){2-4}" "\nMethod&0.1\\,s&1\\,s&10\\,s&cut found (\\%)", rows))
    write("numbers.tex", "".join(f"\\newcommand{{\\res{k}}}{{{v}}}\n" for k, v in numbers.items()))

    paper_figures.draw(out / "figs", ROOT, forms, search, control, first, passes, radius, ref, fref, transfer, tref)


if __name__ == "__main__":
    main()
