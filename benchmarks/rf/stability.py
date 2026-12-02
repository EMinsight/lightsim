"""Long-run stability of the RF update terms (lumped ports, surface impedance).

Runs of 100 000 steps or more: a lumped port of resistance 0.1, 1, 50 and
1000 ohm driving (a) a short dipole, (b) a short circuit (the terminals tied
by a metal strap beside the gap), (c) an open gap in free space; and a port
inside a copper cavity (surface impedance on all walls, no absorbing
boundary). A run passes when its field energy stays finite and does not grow over the
second half of the run (the PML runs decay to the rounding floor, the closed
copper cavity decays through its wall loss). Usage:

    python benchmarks/rf/stability.py [--device cpu|cuda:0] [--steps 100000] [--out results.json]
"""
import argparse
import json
import time

import numpy as np

import lightsim as ls
from lightsim import rf

C0 = 299792458.0


def port_case(load: str, r_ohm: float, steps: int):
    d = 2e-3
    sim = ls.Simulation(min=[-0.03, -0.03, -0.03], max=[0.03, 0.03, 0.03], mesh=ls.UniformMesh(d), run_time=1.0)
    sim.add_medium(rf.Metal("wire"))
    if load in ("dipole", "short"):
        sim.add_structure(ls.Box([0, 0, -0.02], [0, 0, 0]), "wire")
        sim.add_structure(ls.Box([0, 0, d], [0, 0, 0.02 + d]), "wire")
    if load == "short":
        # strap beside the gap: wire from the lower to the upper terminal two cells away
        sim.add_structure(ls.Box([0, 0, 0], [2 * d, 0, 0]), "wire")
        sim.add_structure(ls.Box([2 * d, 0, 0], [2 * d, 0, d]), "wire")
        sim.add_structure(ls.Box([0, 0, d], [2 * d, 0, d]), "wire")
    f0 = 3e9
    sim.add_port(rf.LumpedPort("p", [0, 0, 0], [0, 0, d], "z", [f0], resistance=r_ohm, signal=ls.GaussianPulse(f0, 2e9)))
    sim.shutoff = None
    sim.shutoff_interval = max(10, steps // 200)
    dt, _ = sim.time_info()
    sim.run_time = steps * dt
    return sim


def copper_cavity(steps: int):
    a, b, c = 22.86e-3, 10.16e-3, 30e-3
    h = [a / 24, b / 10, c / 30]
    w = [2 * x for x in h]
    sim = ls.Simulation(min=[-w[0], -w[1], -w[2]], max=[a + w[0], b + w[1], c + w[2]], mesh=ls.UniformMesh(h), run_time=1.0)
    sim.set_boundaries(x=ls.PEC_WALL, y=ls.PEC_WALL, z=ls.PEC_WALL)
    sim.add_structure(ls.Box([-w[0], -w[1], -w[2]], [a + w[0], b + w[1], c + w[2]]), rf.Metal("copper", rf.COPPER))
    sim.add_structure(ls.Box([0, 0, 0], [a, b, c]), ls.Medium("air"))
    sim.add_port(rf.LumpedPort("p", [a / 2, 0, c / 2], [a / 2, h[1], c / 2], "y", [8.2e9], resistance=50.0, signal=ls.GaussianPulse(8.2e9, 2e9)))
    sim.shutoff_interval = max(10, steps // 200)
    dt, _ = sim.time_info()
    sim.run_time = steps * dt
    return sim


def check(res):
    """(finite, final / peak, growth): growth = largest energy of the second
    half of the run over the energy at a quarter of it, floored at 1e-9 of
    the peak (a stable run decays or stays at the rounding floor; an unstable
    term grows exponentially)."""
    e = np.asarray(res.stats["energy"], float)
    finite = bool(np.all(np.isfinite(e))) and e.size > 4
    if not finite:
        return False, float("nan"), float("inf")
    peak = float(np.max(e))
    mid = max(float(e[e.size // 4]), 1e-9 * peak)
    return True, float(e[-1] / peak), float(np.max(e[e.size // 2:]) / mid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = []
    cases = [(f"{load}, R = {r:g} ohm", port_case(load, r, a.steps)) for load in ("dipole", "short", "open") for r in (0.1, 1.0, 50.0, 1000.0)]
    cases.append(("copper cavity, R = 50 ohm", copper_cavity(a.steps)))
    for name, sim in cases:
        t = time.time()
        res = sim.run(device=a.device)
        finite, last, rise = check(res)
        ok = finite and rise <= 1.0 + 1e-6
        dt, n = sim.time_info()
        rows.append({"case": name, "steps": res.stats["steps"], "dt": dt, "finite": finite, "final_over_peak": last, "growth": rise, "pass": ok, "seconds": time.time() - t, "device": a.device, "backend": res.stats["backend"]})
        print(f"{name:32s} steps {res.stats['steps']:7d} dt {dt:.3e} s  final/peak {last:.2e}  {'PASS' if ok else 'FAIL'}  ({time.time() - t:.1f} s, {res.stats['backend']})", flush=True)
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)
    print("## done stability")


if __name__ == "__main__":
    main()
