"""Q of the TE101 mode of the copper cavity (rf_copper_cavity_q geometry, cells a/24m, b/10m, d/30m) against
Pozar's formula at refinement m, the cavity's energy recorded every m steps (an energy monitor: on a GPU its box is
summed on the device); three estimators of the decay rate over the last 60 % of the run:
  sub20: ln U sampled every 20 m steps (the validation case's estimator),
  box:   ln of U averaged over sliding windows of 40 ripple periods (the energy ripples at 2 f: E and H energies
         sampled at different times), then a straight-line fit,
  sub7:  every 7 m steps (to show the scatter of the sampled estimator).
    python benchmarks/rf/copper_cavity_q.py M [--device cpu|cuda:0] [--out f.jsonl]

LIGHTSIM_RF_BREAK=sibc_shunt leaves the H samples inside the copper free (the first cell inside then shunts the
surface impedance; read only by a build with the cargo feature `break-switches`, see README.md)."""
import argparse, json, time, os
import numpy as np
import lightsim as ls
from lightsim import rf
MU0, ETA0, C0 = 1.25663706212e-6, 376.730313412, 299792458.0
ap = argparse.ArgumentParser()
ap.add_argument("m", type=int)
ap.add_argument("--device", default="cpu")
ap.add_argument("--run-time", type=float, default=45e-9)
ap.add_argument("--sigma", type=float, default=5.8e7)
ap.add_argument("--out", default=None)
A = ap.parse_args()
a, b, d = 22.86e-3, 10.16e-3, 30e-3
m = A.m
h = [a / (24 * m), b / (10 * m), d / (30 * m)]
w = [2 * v for v in h]
sim = ls.Simulation(min=[-w[0], -w[1], -w[2]], max=[a + w[0], b + w[1], d + w[2]], mesh=ls.UniformMesh(h), run_time=A.run_time)
sim.set_boundaries(x=ls.PEC_WALL, y=ls.PEC_WALL, z=ls.PEC_WALL)
sim.add_structure(ls.Box([-w[0], -w[1], -w[2]], [a + w[0], b + w[1], d + w[2]]), rf.Metal("copper", conductivity=A.sigma))
sim.add_structure(ls.Box([0, 0, 0], [a, b, d]), ls.Medium("vacuum2"))
f101 = C0 / 2 * np.sqrt(1 / a**2 + 1 / d**2)
sim.add_source(ls.PointDipole((a / 2, b / 2, d / 2), "Ey", ls.GaussianPulse(f101, 0.5e9)))
sim.add_monitor(ls.EnergyMonitor("u", (0, 0, 0), (a, b, d), interval=m))
sim.shutoff = None
t0 = time.time()
r = sim.run(device=A.device)
sec = time.time() - t0
t, u = (np.asarray(v, dtype=float) for v in r.energy("u"))
dt = t[1] - t[0]
n = len(u)
rs = np.sqrt(np.pi * f101 * MU0 / A.sigma)
k = 2 * np.pi * f101 / C0
qa = (k * a * d) ** 3 * b * ETA0 / (2 * np.pi**2 * rs) / (2 * a**3 * b + 2 * b * d**3 + a**3 * d + a * d**3)
def q_of(tt, uu):
    i0 = int(len(uu) * 0.4)
    s = np.polyfit(tt[i0:], np.log(uu[i0:]), 1)[0]
    return 2 * np.pi * f101 / (-s)
out = {}
for s in (20, 7):
    out[f"sub{s}"] = q_of(t[::s], u[::s]) / qa
L = int(round(40 / (2 * f101 * dt)))
c = np.cumsum(np.concatenate([[0], u]))
ub = (c[L:] - c[:-L]) / L
tb = t[: len(ub)] + (L - 1) * dt / 2
out["box"] = q_of(tb, ub) / qa
row = {"m": m, "h_mm": [v * 1e3 for v in h], "sigma": A.sigma, "q_pozar": qa, "ratios": out, "device": A.device, "backend": r.stats.get("backend"),
       "break": os.environ.get("LIGHTSIM_RF_BREAK", ""), "samples": n, "dt": dt, "seconds": sec}
print(json.dumps(row), flush=True)
if A.out:
    open(A.out, "a").write(json.dumps(row) + "\n")
