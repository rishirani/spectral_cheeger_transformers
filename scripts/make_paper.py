"""Turn the result files into the tables, numbers and figure of the paper.

python scripts/make_paper.py --out <folder of the paper>   writes tables/*.tex and the figures there (see paper_figures.py).
All excesses use one reference per graph: the best cut in any result file for that graph.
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
SCT, PLUS = "diverse beam 64", "SCT + moves"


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
FINAL = f"{LARGE}, beam + moves (GPU)"  # the default SCT, chosen in experiments/model_choice
METIS, MULTI, ILS = "METIS + MQI", "spectral multistart", "control: single-node moves, beam"
OTHERS = {"Core": f"{LARGE}, beam + moves", "NoMoves": f"{LARGE}, beam (GPU)", "Small": f"{SMALL}, beam + moves (GPU)",
          "Metis": METIS, "MetisAll": f"{METIS} (all cores)", "Multi": MULTI, "Moves": ILS, "MovesAll": f"{ILS} (all cores)",
          "None": "control: no improvement, beam"}


def transfer_tables(write, runs, ref, numbers, f2):
    """Test graphs of three sizes: transfer, the comparison with classical solvers, and the ablation of the network."""
    final = lambda n, m, fam=None: np.array([100 * (r["best"] / ref[n][tuple(g)] - 1) for (k, *g), r in sorted(runs[n].items())
                                             if k == m and fam in (None, g[0])])
    cell = lambda n, m, fam=None: f2(final(n, m, fam).mean())
    found = lambda n, m: f"{100 * (final(n, m) < 1e-6).mean():.0f}"
    cuts = lambda n, m: f"{np.median([r['candidates'] for (k, *_), r in runs[n].items() if k == m]):,.0f}".replace(",", "{,}")
    rows = []
    for m, name in (("spectral cut", "Spectral cut"), (f"{METIS}, time of 10 passes", "METIS, time of 10 passes"), (METIS, "METIS"), (MULTI, "Spectral multistart"),
                    (f"{SMALL}, 10 passes", "SCT trained at $N=100$, 10 passes"),
                    (OTHERS["Small"], "SCT trained at $N=100$, beam search"),
                    (f"{LARGE}, 10 passes", "SCT trained at $N=1{,}000$, 10 passes"),
                    (FINAL, "SCT trained at $N=1{,}000$, beam search")):
        rows.append(" & ".join([name, *(cell(n, m) for n in SIZES)]) + r"\\" + (r"\midrule" if m in (MULTI, OTHERS["Small"]) else ""))
    write("transfer.tex", table("lccc", "Test size $N$&100&1{,}000&10{,}000", rows))

    kinds = (FINAL, OTHERS["Small"], METIS, OTHERS["MetisAll"], MULTI)
    rows = [" & ".join([name, *(cell(n, m, f) for n in (1000, 10000) for m in kinds)]) + r"\\" for f, name in FAMILIES.items()]
    head = "SCT&SCT, $N{=}100$&METIS&METIS, 10 cores&Multistart"
    write("transfer_family.tex", table("lcccccccccc", r"&\multicolumn{5}{c}{$N=1{,}000$, 10\,s}&\multicolumn{5}{c}{$N=10{,}000$, 60\,s}\\\cmidrule(lr){2-6}\cmidrule(lr){7-11}"
                                       "\nFamily" + ("&" + "&".join(r"\rotatebox{90}{%s}" % h for h in head.split("&"))) * 2, rows))
    rows = []
    for m, name in ((FINAL, "SCT, GPU"), (OTHERS["Core"], "SCT, one core"), (METIS, "METIS, one core"),
                    (OTHERS["MetisAll"], "METIS, ten cores"), (MULTI, "Spectral multistart, one core")):
        cells = [c for n, t in ((1000, 1), (10000, 10)) for c in (f2(excess(runs[n], m, ref[n], t).mean()), cell(n, m), found(n, m), cuts(n, m))]
        rows.append(" & ".join([name, *cells]) + r"\\" + (r"\midrule" if m == OTHERS["Core"] else ""))
    write("classical.tex", table("lcccrcccr", r"&\multicolumn{4}{c}{$N=1{,}000$}&\multicolumn{4}{c}{$N=10{,}000$}\\\cmidrule(lr){2-5}\cmidrule(lr){6-9}"
                                 "\nMethod&1\\,s&10\\,s&Best found&Cuts&10\\,s&60\\,s&Best found&Cuts", rows))
    rows = []
    for m, name in ((FINAL, "Network, then moves (SCT), GPU"), (OTHERS["Core"], "Network, then moves (SCT), one core"), (OTHERS["NoMoves"], "Network only, GPU"),
                    (ILS, "Moves only (greedy ILS), one core"), (OTHERS["MovesAll"], "Moves only (greedy ILS), ten cores"), (OTHERS["None"], "Nothing (search only), one core")):
        rows.append(" & ".join([name, *(v for n in (1000, 10000) for v in (cell(n, m), found(n, m)))]) + r"\\")
    write("network.tex", table("lcccc", r"&\multicolumn{2}{c}{$N=1{,}000$, 10\,s}&\multicolumn{2}{c}{$N=10{,}000$, 60\,s}\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}"
                               "\nBranches improved by&Excess (\\%)&Best found (\\%)&Excess (\\%)&Best found (\\%)", rows))

    def compare(key, n, a, b, fam=None):
        w, t, l, p = paired(final(n, a, fam), final(n, b, fam))
        numbers[key] = f"{w}/{t}/{l}"
        numbers[key + "P"] = f"={p:.3f}" if p >= 0.001 else "<0.001"
        print(f"test graphs, N = {n}, {fam or 'all families'}: {a} vs {b}: {w}/{t}/{l}, sign test p = {p:.4f}")
    for n, size in ((1000, "K"), (10000, "TenK")):
        numbers[f"T{size}"] = cell(n, FINAL)
        for key, m in OTHERS.items():
            numbers[f"T{size}{key}"] = cell(n, m)
            compare(f"T{size}Vs{key}", n, FINAL, m)
        for key in ("Metis", "Multi", "Moves"):
            compare(f"T{size}CoreVs{key}", n, OTHERS["Core"], OTHERS[key])
        compare(f"T{size}SmallVsMetis", n, OTHERS["Small"], METIS)
        for f, tag in (("many_blocks", "Many"), ("preferential", "Pref"), ("geometric", "Geo"), ("two_blocks", "Two")):
            for key, m in (("", FINAL), ("MetisAll", OTHERS["MetisAll"])):
                numbers[f"T{size}{tag}{key}"] = cell(n, m, f)
            compare(f"T{size}{tag}VsMetisAll", n, FINAL, OTHERS["MetisAll"], f)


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

    transfer_tables(write, transfer, tref, numbers, f2)
    # refining selected cuts against refining every cut, for the classical solvers
    for key, m in (("Metis", "METIS"), ("Multi", "multistart")):
        for tag, name in (("Selected", m), ("Every", f"{m}, refine all")):
            numbers[f"Refine{key}{tag}"] = f2(np.mean([excess(run, name, ref, 10).mean() for run in control.values()]))

    # the choice of the model, on validation graphs
    folder = ROOT / "results/model_choice"
    vals = {}
    for n in (1000, 10000):
        files = {f.stem.removeprefix(f"n{n}_"): read(f.relative_to(ROOT / "results")) for f in sorted(folder.glob(f"n{n}_*.json"))}
        r = references(*files.values())
        vals[n] = {k: excess(run, PLUS, r, np.inf).mean() for k, run in files.items() if k != "other"}
    rows = []
    for name, label in (("sct_shared_c16_n1000_seed0", "$C=16$, trained at $N=1{,}000$ (default)"), ("sct_shared_c16_n100_seed0", "$C=16$, trained at $N=100$"),
                        ("sct_shared_c32_n1000_seed0", "$C=32$, trained at $N=1{,}000$"), ("sct_shared_c64_n1000_seed0", "$C=64$, trained at $N=1{,}000$"),
                        ("sct_stuck_c16_n1000_seed0", "$C=16$, trained at $N=1{,}000$, starts from the search"), ("sct_stuck_c16_n100_seed0", "$C=16$, trained at $N=100$, starts from the search"),
                        ("sct_stuck_c32_n1000_seed0", "$C=32$, trained at $N=1{,}000$, starts from the search")):
        rows.append(" & ".join([label, f2(vals[1000][name]), f2(vals[10000][name])]) + r"\\")
    write("model_choice.tex", table("lcc", "Model&$N=1{,}000$, 10\\,s&$N=10{,}000$, 20\\,s", rows))

    # how often one try improves a cut that single-node moves cannot
    esc = json.loads((folder / "escape_sct_shared_c16_n1000_seed0.json").read_text())["records"]
    print("steps in the escape file:", sorted({r["step"] for r in esc}))
    for n, tag in ((1000, "K"), (10000, "TenK")):
        for key, test in (("Moves", lambda x: x == "perturb, moves"), ("SCT", lambda x: x.startswith("perturb, SCT, moves"))):
            v = [r["success"] for r in esc if r["n"] == n and test(r["step"])]
            assert len(v) == 25, (key, n, len(v))
            numbers[f"Escape{key}{tag}"] = f"{100 * np.mean(v):.0f}"

    write("numbers.tex", "".join(f"\\newcommand{{\\res{k}}}{{{v}}}\n" for k, v in numbers.items()))

    paper_figures.draw(out / "figs", ROOT, forms, search, passes, radius, ref, transfer, tref)


if __name__ == "__main__":
    main()
