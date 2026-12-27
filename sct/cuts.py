"""Python interface to csrc/cuts.cpp, which is compiled on first use."""
import ctypes as C
import os
import subprocess
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SRC, _LIB = _ROOT / "csrc/cuts.cpp", _ROOT / "build/libcuts.so"


def _load():
    if not _LIB.exists() or _LIB.stat().st_mtime < _SRC.stat().st_mtime:
        _LIB.parent.mkdir(exist_ok=True)
        tmp = _LIB.with_suffix(f".{os.getpid()}")
        subprocess.check_call([os.environ.get("CXX", "c++"), "-O3", "-std=c++17", "-shared", "-fPIC", str(_SRC), "-o", str(tmp)])
        os.replace(tmp, _LIB)
    lib = C.CDLL(str(_LIB))
    i32 = np.ctypeslib.ndpointer(np.int32, flags="C")
    i8 = np.ctypeslib.ndpointer(np.int8, flags="C")
    f64 = np.ctypeslib.ndpointer(np.float64, flags="C")
    graph = [C.c_int32, i32, i32]
    lib.sweep.argtypes, lib.sweep.restype = graph + [f64, i8], C.c_double
    for name in ("conductance", "moves", "mqi", "refine"):
        f = getattr(lib, name)
        f.argtypes, f.restype = graph + [i8], C.c_double
    lib.perturb.argtypes, lib.perturb.restype = graph + [i8, C.c_int32, C.c_int32, C.c_uint64], None
    return lib


_lib = _load()


def _cut(x):
    return np.array(x, dtype=np.int8, order="C")  # always a copy


def conductance(g, x):
    return _lib.conductance(g.n, g.indptr, g.indices, _cut(x))


def sweep(g, z):
    """Best threshold cut of z. Returns (conductance, 0/1 array)."""
    x = np.empty(g.n, np.int8)
    return _lib.sweep(g.n, g.indptr, g.indices, np.ascontiguousarray(z, np.float64), x), x


def _improve(name):
    def f(g, x):
        x = _cut(x)
        return getattr(_lib, name)(g.n, g.indptr, g.indices, x), x
    f.__name__ = name
    return f


moves, mqi, refine = _improve("moves"), _improve("mqi"), _improve("refine")


def perturb(g, x, radius, rng, connected=True):
    """Random element of the Hamming ball around x: k flips with k uniform in 1..radius."""
    x = _cut(x)
    k = int(rng.integers(1, max(1, int(radius)) + 1))
    _lib.perturb(g.n, g.indptr, g.indices, x, k, int(connected), int(rng.integers(2**63)))
    return x


def key(x):
    """Identifies a cut; a set and its complement get the same key."""
    return np.packbits(x if x[0] else 1 - x).tobytes()
