"""Real networks from the SuiteSparse Matrix Collection, as simple unweighted graphs on their largest component.

They are downloaded on first use into data/, which git ignores.
"""
import io
import subprocess
import tarfile
from pathlib import Path

import numpy as np

from . import graphs

NETWORKS = {
    "Power grid": "Newman/power",
    "Road network": "DIMACS10/luxembourg_osm",
    "Collaboration network": "SNAP/ca-GrQc",
    "Communication network": "SNAP/email-Enron",
    "Finite-element mesh": "DIMACS10/fe_4elt2",
}
URL = "https://suitesparse-collection-website.herokuapp.com/MM/{}.tar.gz"
FOLDER = Path(__file__).resolve().parents[1] / "data"


def network(name):
    path = NETWORKS[name]
    short = path.split("/")[1]
    file = FOLDER / f"{short}.tar.gz"
    if not file.exists():
        FOLDER.mkdir(exist_ok=True)
        part = file.with_suffix(".part")
        subprocess.check_call(["curl", "-sfL", "-m", "300", "-o", str(part), URL.format(path)])  # curl has the certificates of the system
        part.rename(file)
    with tarfile.open(file) as t:
        text = t.extractfile(f"{short}/{short}.mtx").read()
    lines = io.BytesIO(text)
    line = lines.readline()
    while line.startswith(b"%"):
        line = lines.readline()
    n = int(line.split()[0])
    edges = np.loadtxt(lines, usecols=(0, 1), dtype=np.int64) - 1
    return graphs.from_edges(n, edges)
