"""Long runs of the surface-impedance update: a cavity (22.86 x 10.16 x 30
mm) in a copper body (`rf.Metal("cu", rf.COPPER)`, fitted over 5-15 GHz),
excited by two broadband dipole pulses (DC up to the top of the grid's
band), the energy in the cavity recorded over the whole run. The energy must
not grow once the sources have stopped (it settles on the static field the
pulses leave and the slowly decaying modes).

    python benchmarks/rf/sibc_long.py STEPS MESH [--device cpu|cuda:0] [--courant 0.99] [--out f.jsonl]

MESH: uniform (24 x 10 x 30 cells in the cavity, walls two cells thick, as
the validation case), explicit_1mm (1 mm cells everywhere, walls three cells
thick), geometry (GeometryMesh for 10 GHz, 3 mm walls).
"""
import argparse
import json

import numpy as np

import lightsim as ls
from lightsim import rf

A, B, C = 22.86e-3, 10.16e-3, 30e-3


def axis(length, h, wn=3):
    return np.array([-wn * h + k * h for k in range(wn)] + list(np.linspace(0, length, int(round(length / h)) + 1)) + [length + k * h for k in range(1, wn + 1)])


def build(which, courant):
    if which == "geometry":
        w = [3e-3] * 3
        sim = ls.Simulation(min=[-w[0], -w[1], -w[2]], max=[A + w[0], B + w[1], C + w[2]], mesh=ls.GeometryMesh(frequency=10e9), run_time=1.0)
    elif which == "explicit_1mm":
        x, y, z = axis(A, 1e-3), axis(B, 1e-3), axis(C, 1e-3)
        w = [-x[0], -y[0], -z[0]]
        sim = ls.Simulation(min=[x[0], y[0], z[0]], max=[x[-1], y[-1], z[-1]], mesh=ls.ExplicitMesh(x, y, z), run_time=1.0)
    else:
        h = [A / 24, B / 10, C / 30]
        w = [2 * v for v in h]
        sim = ls.Simulation(min=[-w[0], -w[1], -w[2]], max=[A + w[0], B + w[1], C + w[2]], mesh=ls.UniformMesh(h), run_time=1.0)
    sim.courant = courant
    sim.add_structure(ls.Box([-2 * v for v in w], [A + 2 * w[0], B + 2 * w[1], C + 2 * w[2]]), rf.Metal("cu", rf.COPPER, band=(5e9, 15e9)))
    sim.add_structure(ls.Box([0, 0, 0], [A, B, C]), ls.Medium("air"))
    sim.set_boundaries(x=ls.PEC_WALL, y=ls.PEC_WALL, z=ls.PEC_WALL)
    return sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", type=int)
    ap.add_argument("mesh", choices=["uniform", "explicit_1mm", "geometry"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--courant", type=float, default=0.99)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sim = build(a.mesh, a.courant)
    dt, _ = sim.time_info()
    fmax = 1 / (2 * dt)
    c = [A / 2, B / 2, C / 2]
    sim.add_source(ls.PointDipole((c[0] + 13e-9, c[1] - 7e-9, c[2] + 5e-9), "Ez", ls.GaussianPulse(0.3 * fmax, 0.3 * fmax)))
    sim.add_source(ls.PointDipole((c[0] - 21e-9, c[1] + 11e-9, c[2] - 9e-9), "Ex", ls.GaussianPulse(0.45 * fmax, 0.35 * fmax), name="s2"))
    sim.add_monitor(ls.EnergyMonitor("u", (0, 0, 0), (A, B, C), interval=max(1, a.steps // 2000)))
    sim.shutoff = None
    sim.run_time = a.steps * dt
    try:
        r = sim.run(device=a.device)
        _, u = (np.asarray(v) for v in r.energy("u"))
        n = len(u)
        after = u[n // 10:]
        # largest rise of the energy over any later sample, after the sources
        rise = float(np.max(np.maximum.accumulate(after[::-1])[::-1] / np.maximum(after, 1e-300)))
        row = {"mesh": a.mesh, "courant": a.courant, "dt": dt, "steps": a.steps, "device": a.device, "backend": r.stats["backend"],
               "energy_at": {str(int(f * a.steps)): float(u[min(n - 1, int(f * n))]) for f in (0.1, 0.3, 0.5, 0.7, 0.9, 0.99)},
               "late_over_mid": float(np.max(u[int(0.8 * n):]) / u[n // 2]), "largest_later_rise": rise, "seconds": r.stats["seconds"]}
    except Exception as ex:
        row = {"mesh": a.mesh, "courant": a.courant, "dt": dt, "steps": a.steps, "device": a.device, "failed": str(ex)[:200]}
    print(json.dumps(row), flush=True)
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
