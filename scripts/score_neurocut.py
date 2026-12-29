"""Conductance of the cuts that NeuroCUT wrote for the real networks, as they are and after the refinement that all searches share.

Usage: python scripts/score_neurocut.py <results folder of the run>/test_set --log <output of the run> --out <file>
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurocut_export import TEST
from sct import cuts
from sct.networks import network


def steps(log):
    """Seconds of the node moves on each network, from the last progress bar before each 'Done test_set' line."""
    out, last = {}, None
    for line in re.split(r"[\r\n]+", Path(log).read_text(errors="replace")):
        if m := re.search(r"\b(\d+)/\1 \[([\d:]+)<", line):
            last = int(m[1]), sum(int(x) * 60**i for i, x in enumerate(reversed(m[2].split(":"))))
        elif m := re.match(r"Done test_set (\d+)", line):
            out[int(m[1])] = last
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--log", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    times, records = steps(a.log), []
    for i, name in enumerate(TEST, 1):
        file = Path(a.folder) / str(i) / "cuts.txt"
        if not file.exists():
            print(name, "not finished")
            continue
        g, x = network(name), np.array(file.read_text().split(), dtype=int)
        assert len(x) == g.n and set(np.unique(x)) <= {0, 1}
        raw, (refined, _) = cuts.conductance(g, x), cuts.refine(g, x.astype(cuts.sweep(g, np.arange(g.n, dtype=float))[1].dtype))
        moves, seconds = times[i]
        # normalized cut, as the NeuroCUT code reports it, to check that nodes and edges match
        ncut = cuts.conductance(g, x) * (1 + min(g.deg[x == 1].sum(), g.deg[x == 0].sum()) / max(g.deg[x == 1].sum(), g.deg[x == 0].sum()))
        records.append(dict(network=name, n=g.n, method="NeuroCUT", best=float(raw), refined=float(refined), normalized_cut=float(ncut), moves=moves, seconds=seconds))
        print(f"{name:24s} conductance {raw:.6f}   refined {refined:.6f}   normalized cut {ncut:.6f}   {moves} moves, {seconds} s")
    Path(a.out).write_text(json.dumps(dict(meta=dict(note="one CPU core, no time limit"), records=records)))


if __name__ == "__main__":
    main()
