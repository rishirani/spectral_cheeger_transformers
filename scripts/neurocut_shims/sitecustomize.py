"""Loaded by Python at start-up: lets the NeuroCUT code of 2024 run with current numpy and without the C library of pyclustering."""
import warnings, numpy
numpy.warnings = warnings
for k, v in dict(int=int, float=float, bool=bool, object=object).items():
    if k not in numpy.__dict__: setattr(numpy, k, v)
try:
    from pyclustering.core.wrapper import ccore_library
    ccore_library.workable = staticmethod(lambda: False)
except ImportError:
    pass
