"""Long runs of a cavity in a copper body (surface impedance, `rf.Metal`
with a conductivity), on several meshes: the energy in the cavity over 1e6
or more steps from a broadband start (two dipole pulses reaching the top of
the grid's band). Found by the long runs of `cfl.py long --cases own`: the
energy can grow after several 1e5 steps; this script tells the mesh apart
from the surface-impedance update.

    python benchmarks/mesh/cfl_sibc.py STEPS MESH DEVICE [SIGMA] [COURANT]

MESH: uniform (24 cells along a, walls two cells thick, as the validation
case), geometry (GeometryMesh for 10 GHz, 3 mm walls), geometry_max1mm,
geometry_spw40, explicit_w1_i1 (1 mm cells inside the walls and in the
cavity, walls three cells thick), explicit_w1_i15 (1 mm in the walls,
1.5 mm inside), explicit_w15_i1 (the reverse).
"""
import json
import sys

import numpy as np

import lightsim as ls
from lightsim import rf

UM = 1e-6
A, B, C = 22.86e-3, 10.16e-3, 30e-3


def axis(length, hw, hi, wn=3):
    xs = [-wn * hw + k * hw for k in range(wn)] + list(np.linspace(0, length, int(round(length / hi)) + 1)) + [length + k * hw for k in range(1, wn + 1)]
    return np.array(xs)


def build(which, sigma, courant):
    if which.startswith("geometry"):
        w = [3e-3] * 3
        kw = {"geometry_max1mm": dict(max_step=1e-3), "geometry_spw40": dict(steps_per_wavelength=40)}.get(which, {})
        sim = ls.Simulation(min=[-w[0], -w[1], -w[2]], max=[A + w[0], B + w[1], C + w[2]], mesh=ls.GeometryMesh(frequency=10e9, **kw), run_time=1.0)
    elif which.startswith("explicit"):
        hw, hi = {"explicit_w1_i15": (1e-3, 1.5e-3), "explicit_w15_i1": (1.5e-3, 1e-3), "explicit_w1_i1": (1e-3, 1e-3)}[which]
        x, y, z = axis(A, hw, hi), axis(B, hw, hi), axis(C, hw, hi)
        w = [-x[0], -y[0], -z[0]]
        sim = ls.Simulation(min=[x[0], y[0], z[0]], max=[x[-1], y[-1], z[-1]], mesh=ls.ExplicitMesh(x, y, z), run_time=1.0)
    else:
        n = [24, 10, 30]
        h = [A / n[0], B / n[1], C / n[2]]
        w = [2 * v for v in h]
        sim = ls.Simulation(min=[-w[0], -w[1], -w[2]], max=[A + w[0], B + w[1], C + w[2]], mesh=ls.UniformMesh(h), run_time=1.0)
    if courant:
        sim.courant = courant
    sim.add_structure(ls.Box([-2 * v for v in w], [A + 2 * w[0], B + 2 * w[1], C + 2 * w[2]]), rf.Metal("cu", sigma, band=(5e9, 15e9)))
    sim.add_structure(ls.Box([0, 0, 0], [A, B, C]), ls.Medium("air"))
    sim.set_boundaries(x=ls.PEC_WALL, y=ls.PEC_WALL, z=ls.PEC_WALL)
    return sim


def main():
    steps, which, device = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    sigma = float(sys.argv[4]) if len(sys.argv) > 4 else rf.COPPER
    courant = float(sys.argv[5]) if len(sys.argv) > 5 else None
    sim = build(which, sigma, courant)
    rep = sim.mesh_report()
    fmax = 1 / (2 * rep.dt)
    c = [A / 2, B / 2, C / 2]
    sim.add_source(ls.PointDipole((c[0] + 0.013 * UM, c[1] - 0.007 * UM, c[2] + 0.005 * UM), "Ez", ls.GaussianPulse(0.3 * fmax, 0.3 * fmax)))
    sim.add_source(ls.PointDipole((c[0] - 0.021 * UM, c[1] + 0.011 * UM, c[2] - 0.009 * UM), "Ex", ls.GaussianPulse(0.45 * fmax, 0.35 * fmax), name="s2"))
    sim.add_monitor(ls.EnergyMonitor("u", (0, 0, 0), (A, B, C), interval=max(1, steps // 2000)))
    sim.run_time = steps * rep.dt
    r = sim.run(device=device)
    _, u = (np.asarray(v) for v in r.energy("u"))
    n = len(u)
    fr = (0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.99)
    print(json.dumps(dict(mesh=which, sigma=sigma, courant=sim.courant, cells_total=rep.cells_total, dt=rep.dt, steps=steps, device=device, backend=r.stats.get("backend"),
                          energy_at={str(int(f * steps)): float(u[int(f * n)]) for f in fr}, late_over_plateau=float(u[int(0.99 * n)] / u[int(0.5 * n)]))), flush=True)


if __name__ == "__main__":
    main()
