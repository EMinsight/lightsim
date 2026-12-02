"""Backward compatibility of the grids: a hash of the node lists and the time
step of the speed benchmark spec files and of AutoMesh scenes, to compare
between two builds (run once with each build's package on PYTHONPATH):

    PYTHONPATH=<build A>/python python3 benchmarks/mesh/compat_nodes.py a.json
    PYTHONPATH=<build B>/python python3 benchmarks/mesh/compat_nodes.py b.json
    cmp a.json b.json
"""

import glob
import hashlib
import json
import os
import sys

import numpy as np
from lightsim import _core
out = {}
specs = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "speed", "specs", "*.json")))
for p in specs:
    s = open(p).read()
    g = _core.build_grid(s)
    out[p.split("/")[-1]] = hashlib.sha256(b"".join(np.asarray(a, dtype=np.float64).tobytes() for a in g)).hexdigest() + " dt=" + repr(_core.time_info(s)[0])
# AutoMesh scenes of the examples and tests: rebuilt from their parameters
import lightsim as ls
um = 1e-6
for steps in (10, 14, 20, 28):
    for sym in (None, (None, 0.0, None)):
        sim = ls.Simulation(min=(-1*um,-1.5*um,-0.6*um), max=(1*um,1.5*um,0.8*um), mesh=ls.AutoMesh(1.55*um, steps, symmetry=sym, overrides=[((-0.2*um,-0.2*um,0),(0.2*um,0.2*um,0.22*um),(10e-9,10e-9,10e-9))]), run_time=1e-13)
        sim.add_structure(ls.Box((-2*um,-2*um,-2*um),(2*um,2*um,0)), "SiO2")
        sim.add_structure(ls.Box((-2*um,-0.55*um,0),(2*um,-0.05*um,0.22*um)), "Si")
        sim.add_structure(ls.Sphere((0.3*um,0.3*um,0.3*um), 0.2*um), "Si3N4")
        g = _core.build_grid(sim.to_json())
        out[f"auto_{steps}_{sym}"] = hashlib.sha256(b"".join(np.asarray(a, dtype=np.float64).tobytes() for a in g)).hexdigest() + " dt=" + repr(_core.time_info(sim.to_json())[0])
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(len(out))
