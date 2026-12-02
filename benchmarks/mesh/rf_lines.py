"""Radio-frequency conductors on the geometry mesh against the hand-made
meshes of the RF validation cases (crates/lightsim-core/src/validation/rf.rs).

    python benchmarks/mesh/rf_lines.py [microstrip] [cavity] [skin] [--device cpu] [--out results/rf_lines.jsonl]

* `microstrip`: the line of `rf_microstrip` (eps_r 2.2, h 0.794 mm, w 2.46
  mm, zero-thickness PEC strip as a metal sheet on a PEC ground wall): Z0 and
  eps_eff of the quasi-TEM port mode on the grid against Hammerstad and
  Jensen. Hand-made: the validation case's uniform mesh (w / 24, h / 12) and
  two refinements; geometry meshes for 10 GHz with 3 to 24 feature cells.
  Host code (the port-mode solve), nothing is time-stepped.
* `cavity`: the copper cavity of `rf_copper_cavity_q` (22.86 x 10.16 x 30
  mm in a copper body with a surface impedance, `rf.Metal`): frequency of
  TE101 and its Q against the closed forms, on uniform meshes (12, 24, 48
  cells along a, walls on nodes) and on geometry meshes (10, 20, 40 cells
  per wavelength at 1.2 f101).
* `skin`: the mesh report of the same cavity with walls of a bulk conductor
  (`Medium(sigma=5.8e7)`, whose fields enter the grid: the geometry mesh puts
  a skin-depth band in it) against the surface-impedance body: what a band
  under a copper surface would cost.
"""
import argparse
import json
import time

import numpy as np

import lightsim as ls
from lightsim import rf

C0 = 299792458.0
ETA0 = 376.730313412


def emit(out, rec):
    print(json.dumps(rec), flush=True)
    if out:
        with open(out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")


# -- microstrip --------------------------------------------------------------------

ER, HS, W = 2.2, 0.794e-3, 2.46e-3


def hammerstad_jensen(w, h, er):
    u = w / h
    a = 1 + np.log((u**4 + (u / 52) ** 2) / (u**4 + 0.432)) / 49 + np.log(1 + (u / 18.1) ** 3) / 18.7
    b = 0.564 * ((er - 0.9) / (er + 3)) ** 0.053
    ee = (er + 1) / 2 + (er - 1) / 2 * (1 + 10 / u) ** (-a * b)
    f = 6 + (2 * np.pi - 6) * np.exp(-((30.666 / u) ** 0.7528))
    z01 = 60 * np.log(f / u + np.sqrt(1 + (2 / u) ** 2))
    return z01 / np.sqrt(ee), ee


def microstrip_sim(mesh, lx):
    wy, hz = 12 * W, 12 * HS
    sim = ls.Simulation(min=[0, -wy / 2, 0], max=[lx, wy / 2, hz], mesh=mesh, run_time=1e-12)
    sim.set_boundaries(x=ls.PERIODIC, y=ls.PMC_WALL, z=[ls.PEC_WALL, ls.PMC_WALL])
    sim.add_medium(ls.Medium("substrate", eps=ER))
    sim.add_structure(ls.Box([-1, -1, -1], [1, 1, HS]), "substrate")
    sim.add_metal_sheet(rf.MetalSheet("z", HS, min=[-1, -W / 2, HS], max=[1, W / 2, HS], name="strip"))
    return sim


def microstrip(a):
    z_ref, e_ref = hammerstad_jensen(W, HS, ER)
    wy, hz = 12 * W, 12 * HS
    cases = []
    for n in (24, 48, 96):
        dy, dz = W / n, HS / (n // 2)
        cases.append((f"uniform w/{n}, h/{n // 2}" + (" (validation case)" if n == 24 else ""), ls.UniformMesh([W / 24, dy, dz]), 4 * W / 24))
    for fc in (3, 6, 12, 24):
        # (four cells along the line, as the uniform meshes have)
        cases.append((f"geometry 10 GHz, {fc} feature cells", ls.GeometryMesh(frequency=10e9, feature_cells=fc, refine=[("x", -1.0, 1.0, W / 24)]), 4 * W / 24))
    for name, mesh, lx in cases:
        sim = microstrip_sim(mesh, lx)
        rep = sim.mesh_report()
        zn = np.asarray(rep.nodes("z"))
        t = time.time()
        m = rf.tem_mode(sim, 0, 0.0, [0, -wy / 2, 0], [0, wy / 2, hz], [0, 0, HS], 1e9)
        emit(a.out, dict(case="microstrip", mesh=name, cells_plane=rep.axes[1]["cells"] * rep.axes[2]["cells"], ny=rep.axes[1]["cells"], nz=rep.axes[2]["cells"],
                         line_on_strip=bool(np.min(np.abs(zn - HS)) < 1e-12), substrate_cells=int(np.sum(zn <= HS + 1e-12) - 1),
                         z0=m["z0"], z0_ref=z_ref, z0_err=m["z0"] / z_ref - 1, eps_eff=m["neff"] ** 2, eps_eff_ref=e_ref, eps_eff_err=m["neff"] ** 2 / e_ref - 1, seconds=time.time() - t))


# -- copper cavity ----------------------------------------------------------------

A, B, CC = 22.86e-3, 10.16e-3, 30e-3
F101 = 0.5 * C0 * np.sqrt(1 / A**2 + 1 / CC**2)


def cavity_sim(mesh, wall, metal):
    sim = ls.Simulation(min=[-wall[0], -wall[1], -wall[2]], max=[A + wall[0], B + wall[1], CC + wall[2]], mesh=mesh, run_time=40e-9)
    sim.add_structure(ls.Box([-2 * w for w in wall], [A + 2 * wall[0], B + 2 * wall[1], CC + 2 * wall[2]]), metal)
    sim.add_structure(ls.Box([0, 0, 0], [A, B, CC]), ls.Medium("air"))
    sim.set_boundaries(x=ls.PEC_WALL, y=ls.PEC_WALL, z=ls.PEC_WALL)
    return sim


def q_reference(sigma):
    rs = float(rf.surface_resistance(sigma, F101))
    k = 2 * np.pi * F101 / C0
    return (k * A * CC) ** 3 * B * ETA0 / (2 * np.pi**2 * rs) / (2 * A**3 * B + 2 * B * CC**3 + A**3 * CC + A * CC**3)


def cavity(a):
    sigma = rf.COPPER
    metal = rf.Metal("cu", sigma)
    cases = []
    for n in (12, 24, 48):
        nn = [n, max(2, round(n * 10 / 24)), round(n * 30 / 24)]
        h = [A / nn[0], B / nn[1], CC / nn[2]]
        cases.append((f"uniform {n} cells along a (validation case: 24)", ls.UniformMesh(h), [2 * x for x in h]))
    for spw in (10, 20, 40):
        cases.append((f"geometry {spw} cells per wavelength", ls.GeometryMesh(frequency=1.2 * F101, steps_per_wavelength=spw), [3e-3] * 3))
    qa = q_reference(sigma)
    for name, mesh, wall in cases:
        sim = cavity_sim(mesh, wall, metal)
        sim.add_source(ls.PointDipole([0.31 * A, 0.5 * B, 0.23 * CC], "Ey", ls.GaussianPulse(F101, 1e9)))
        sim.add_monitor(ls.ProbeMonitor("p", [0.62 * A, 0.5 * B, 0.41 * CC], ("Ey",)))
        sim.add_monitor(ls.EnergyMonitor("u", [0, 0, 0], [A, B, CC], interval=20))
        rep = sim.mesh_report()
        t = time.time()
        r = sim.run(device=a.device)
        sec = time.time() - t
        dt = sim.time_info()[0]
        _, x = r.time_series("p", "Ey")
        x = np.asarray(x, float).ravel()[len(x) // 10:]
        fs = np.linspace(F101 * 0.97, F101 * 1.03, 6001)
        spec = np.abs(np.exp(2j * np.pi * np.outer(fs, np.arange(len(x)) * dt)) @ (x * np.hanning(len(x))))
        f = float(fs[np.argmax(spec)])
        tt, e = (np.asarray(v) for v in r.energy("u"))
        k = int(0.4 * len(e))
        q = 2 * np.pi * F101 / -np.polyfit(tt[k:], np.log(e[k:]), 1)[0]
        emit(a.out, dict(case="copper_cavity", mesh=name, cells=rep.cells, cells_total=rep.cells_total, dt=rep.dt, steps=rep.run_steps, f101=f, f101_ref=F101, f101_err=f / F101 - 1,
                         q=float(q), q_ref=float(qa), q_err=float(q / qa - 1), device=a.device, backend=r.stats.get("backend"), seconds=sec))


def skin(a):
    for name, metal in (("surface impedance (rf.Metal)", rf.Metal("cu", rf.COPPER)), ("bulk conductor (Medium sigma)", ls.Medium("cu_bulk", eps=1.0, sigma=rf.COPPER))):
        sim = cavity_sim(ls.GeometryMesh(frequency=1.2 * F101), [3e-3] * 3, metal)
        rep = sim.mesh_report()
        emit(a.out, dict(case="skin_band_cost", walls=name, cells=rep.cells, cells_total=rep.cells_total, min_step=rep.min_step, min_step_reason=rep.min_step_reason,
                         dt=rep.dt, steps=rep.run_steps, cell_steps=rep.cells_total * rep.run_steps, memory_bytes=rep.memory_bytes,
                         reasons=[r["rule"] + ": " + r["detail"] for r in rep.reasons if r["rule"] in ("skin depth", "surface impedance")]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="*", default=["microstrip", "cavity", "skin"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    for w in a.what:
        {"microstrip": microstrip, "cavity": cavity, "skin": skin}[w](a)


if __name__ == "__main__":
    main()
