"""Where the geometry mesh should put a planar face between two dielectrics:
on a mesh line (`face_lines="node"`), at a cell centre (`"centre"`), a
quarter of a cell from a line (`"quarter"`, the nearer line on the side of
the higher index) or wherever it falls (`"free"`), for both polarisations.

    python benchmarks/mesh/face_placement.py xsec [--out results/face_placement.jsonl]
    python benchmarks/mesh/face_placement.py fdtd --device cuda:0 [--out ...]

`xsec`: the effective index of the port mode on the FDTD grid (the
rasterised, sub-pixel-smoothed permittivity the run uses, cell weighting),
host code:
  * a 220 nm silicon slab in oxide (2-D, invariant z), E parallel to the
    faces (`tm`: E_z only) and E normal to them (`te`), against the exact
    slab dispersion;
  * the silicon wire (480 x 220 nm) and the nitride wire (1000 x 400 nm) of
    benchmarks/subpixel, TE0 (E mostly normal to the side walls, parallel to
    the top and bottom) and TM0 (the other way round), against the
    Richardson limit of the conforming mode solver
    (benchmarks/subpixel/results/placement.jsonl).
`fdtd`: the silicon wire in a 3-D FDTD run, TE0 or TM0 launched by a mode
source, the index from the phase between two mode monitors 1.2 um apart
(with `--xfine 3` also with cells along the guide three times finer, which
removes most of the grid dispersion of the propagation from the index).

Cells per wavelength `spw` set the mesh (cells of 1.55 um / (n spw) in each
medium, 3 feature cells across thin layers, grading 1.3).
"""
import argparse
import json
import math
import sys
import time

import numpy as np

import lightsim as ls
from lightsim import invdes
from lightsim.spec import PML, Box, Medium

LAM = 1.55e-6
C0 = 299792458.0
F0 = C0 / LAM
N_OX, N_SI, N_SIN = 1.444, 3.5, 2.0
MODES = ("node", "centre", "free")


def slab_exact():
    from scipy.optimize import brentq

    k0 = 2 * np.pi / LAM
    e1, e2, t = N_SI**2, N_OX**2, 0.22e-6

    def f(n, pol):
        kx = k0 * np.sqrt(e1 - n * n)
        g = k0 * np.sqrt(n * n - e2)
        return np.tan(kx * t / 2) - (e1 / e2 if pol else 1.0) * g / kx

    return brentq(lambda n: f(n, 0), 2.6, 3.0), brentq(lambda n: f(n, 1), 1.6, 2.3)


def mesh(spw, mode):
    return ls.GeometryMesh(LAM, spw, face_lines=mode)


def slab(spw, mode, pol, offset):
    pml = PML(layers=8, inside=True)
    sim = ls.Simulation(min=[-0.3e-6, -1.2e-6], max=[0.3e-6, 1.2e-6], mesh=mesh(spw, mode), run_time=1e-14,
                        boundaries={"x": [pml, pml], "y": [pml, pml]}, background="clad", polarization=pol)
    sim.add_medium(Medium("clad", eps=N_OX**2))
    sim.add_medium(Medium("core", eps=N_SI**2))
    sim.add_structure(Box([-1.0, -0.11e-6 + offset], [1.0, 0.11e-6 + offset]), "core")
    rep = sim.mesh_report()
    h = 1.0e-6
    p = invdes.port_mode(sim, "in", 0, 0.0, [0.0, -h], [0.0, h], F0, "+", polarization=pol)
    return float(np.real(np.asarray(p.neff).ravel()[0])), rep


WIRES = {
    "silicon_wire": dict(w=0.48e-6, t=0.22e-6, core=N_SI, half=(1.2e-6, 0.96e-6)),
    "nitride_wire": dict(w=1.0e-6, t=0.4e-6, core=N_SIN, half=(2.4e-6, 1.6e-6)),
}


def wire_xsec(name, spw, mode, offset):
    c = WIRES[name]
    ly, lz = c["half"]
    pml = PML(layers=8, inside=True)
    sim = ls.Simulation(min=[-0.3e-6, -ly, -lz], max=[0.3e-6, ly, lz], mesh=mesh(spw, mode), run_time=1e-14,
                        boundaries={"x": [pml, pml], "y": [pml, pml], "z": [pml, pml]}, background="clad")
    sim.add_medium(Medium("clad", eps=N_OX**2))
    sim.add_medium(Medium("core", eps=c["core"] ** 2))
    sim.add_structure(Box([-1.0, -c["w"] / 2 + offset, -c["t"] / 2 + offset], [1.0, c["w"] / 2 + offset, c["t"] / 2 + offset]), "core")
    rep = sim.mesh_report()
    hy, hz = 0.85 * ly, 0.85 * lz
    p = invdes.port_mode(sim, "in", 0, 0.0, [0.0, -hy, -hz], [0.0, hy, hz], F0, "+", num_modes=2)
    return [float(v) for v in np.real(np.asarray(p.neff).ravel())[:2]], rep


def references():
    out = {}
    for line in open("benchmarks/subpixel/results/placement.jsonl"):
        r = json.loads(line)
        if "reference" in r and r["case"] in WIRES:
            out[r["case"]] = r["reference"]
    return out


def emit(out, rec):
    print(json.dumps(rec), flush=True)
    if out:
        with open(out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")


def cmd_xsec(a):
    te, tm = slab_exact()
    refs = references()
    # the structure moved by a few offsets (fractions of the core cell) so
    # that "free" samples several face positions; the placing modes follow
    # the faces wherever they are
    offsets = [0.0, 0.37e-9, 2.9e-9, 5.3e-9]
    for spw in a.spw:
        for mode in a.modes:
            for off in offsets:
                for pol, ref, what in (("tm", te, "E parallel"), ("te", tm, "E normal")):
                    n, rep = slab(spw, mode, pol, off)
                    emit(a.out, dict(case="slab_2d", pol=what, spw=spw, mode=mode, offset=off, neff=n, reference=ref, error=n - ref, cells=rep.cells, min_step=rep.min_step))
                for name in WIRES:
                    v, rep = wire_xsec(name, spw, mode, off)
                    for k, mn in enumerate(("TE0", "TM0")):
                        emit(a.out, dict(case=name, pol=mn, spw=spw, mode=mode, offset=off, neff=v[k], reference=refs[name][k], error=v[k] - refs[name][k], cells=rep.cells, min_step=rep.min_step))


def wire_fdtd(spw, mode, device, offset, run_fs, k, xfine):
    LX, LY, LZ = 3.6e-6, 2.4e-6, 1.92e-6
    pml = PML(layers=12)
    m = mesh(spw, mode)
    if xfine > 1:
        # cells along the guide `xfine` times finer than the core's: less grid
        # dispersion of the propagation, so the index error is the cross-section's
        m["overrides"] = [{"min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0], "dx": [LAM / (N_SI * spw * xfine), 1.0, 1.0]}]
    sim = ls.Simulation(min=[-LX / 2, -LY / 2, -LZ / 2], max=[LX / 2, LY / 2, LZ / 2], mesh=m, run_time=run_fs * 1e-15,
                        boundaries={"x": [pml, pml], "y": [pml, pml], "z": [pml, pml]}, background="clad")
    sim.add_medium(Medium("clad", eps=N_OX**2))
    sim.add_medium(Medium("core", eps=N_SI**2))
    sim.add_structure(Box([-1.0, -0.24e-6 + offset, -0.11e-6 + offset], [1.0, 0.24e-6 + offset, 0.11e-6 + offset]), "core")
    xs, x1, x2 = -1.2e-6, -0.3e-6, 0.9e-6
    hy, hz = 1.0e-6, 0.8e-6
    prof = lambda x: invdes.port_mode(sim, "p", 0, x, [x, -hy, -hz], [x, hy, hz], F0, "+", num_modes=2).profiles[k]  # noqa: E731
    sim.add_source(ls.ModeSource(0, xs, "+", [xs, -hy, -hz], [xs, hy, hz], prof(xs), ls.GaussianPulse(F0, 0.15 * F0)))
    sim.add_monitor(ls.ModeMonitor("m1", 0, x1, [x1, -hy, -hz], [x1, hy, hz], [F0], [prof(x1)]))
    sim.add_monitor(ls.ModeMonitor("m2", 0, x2, [x2, -hy, -hz], [x2, hy, hz], [F0], [prof(x2)]))
    rep = sim.mesh_report()
    t = time.time()
    r = sim.run(device=device)
    sec = time.time() - t
    a1 = r.mode_amplitudes("m1")[0][0]
    a2 = r.mode_amplitudes("m2")[0][0]
    # the monitors sit on mesh lines (snap): their distance is exact
    ph = np.angle(a2 / a1)  # fields exp(i (beta x - w t))
    k0 = 2 * np.pi / LAM
    guess = (2.44, 1.77)[k]
    best = min(((ph + 2 * np.pi * m) / (k0 * (x2 - x1)) for m in range(-2, 12)), key=lambda v: abs(v - guess))
    return float(best), rep, sec, r


def cmd_fdtd(a):
    refs = references()["silicon_wire"]
    for xfine in a.xfine:
        for spw in a.spw:
            for mode in a.modes:
                for off in ([0.0, 2.9e-9] if mode == "free" else [0.0]):
                    for k, pol in enumerate(("TE0", "TM0")):
                        n, rep, sec, r = wire_fdtd(spw, mode, a.device, off, a.run_fs, k, xfine)
                        emit(a.out, dict(case="silicon_wire_fdtd", pol=pol, spw=spw, xfine=xfine, mode=mode, offset=off, neff=n, reference=refs[k], error=n - refs[k], cells=rep.cells,
                                         cells_total=rep.cells_total, dt=rep.dt, steps=rep.run_steps, seconds=sec, device=a.device, backend=r.stats.get("backend")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["xsec", "fdtd"])
    ap.add_argument("--spw", default="10,14,20,28,40")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--run-fs", type=float, default=300.0)
    ap.add_argument("--xfine", default="1", help="cells along the guide this many times finer than the core's (comma-separated)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    a.spw = [float(v) for v in a.spw.split(",")]
    a.modes = a.modes.split(",")
    a.xfine = [float(v) for v in a.xfine.split(",")]
    {"xsec": cmd_xsec, "fdtd": cmd_fdtd}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
