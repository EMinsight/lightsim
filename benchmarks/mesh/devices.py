"""Held-out devices of the mesh benchmarks.

Every builder takes a mesh dict (``UniformMesh``, ``AutoMesh``,
``GeometryMesh``) and returns ``(simulation, outputs)``: ``outputs(results)``
gives the quantity whose accuracy per cell is measured. None of these devices
was used to tune the mesher's rules.

* ``slab_mode``: the mode index of a 220 nm silicon slab in oxide at
  1.55 um, E normal to the slab (the hard polarisation: the normal field
  jumps at both faces). 2-D, Bloch-periodic along the guide: the guided mode
  at a fixed wavevector rings at one frequency, found by harmonic inversion;
  the index is ``c k / (2 pi f)``. Reference: the exact slab dispersion.
* ``ring``: the resonance of a silicon ring (radius 1.5 um, width 0.45 um)
  in oxide near 1.55 um, in-plane E (the mean of the clockwise and
  counter-clockwise pair, which a mesh without the ring's symmetry splits).
  2-D. Reference: a converged run.
* ``grating``: transmission of a silicon grating (period 0.62 um, 50 % fill,
  220 nm) on oxide at normal incidence, five wavelengths. 2-D, periodic.
  Reference: a converged run.
* ``patch``: the resonance of a rectangular patch antenna on a 1.6 mm
  substrate (eps 4.4) over a ground plane, PEC patch 35 um thick, 3-D,
  near 2.4 GHz. Reference: a converged run.
* ``rf_patch``: the probe-fed patch of ``rf_patch.py`` (metal sheets, a
  lumped port), frequency of the S11 minimum. Reference: a converged run.
* ``copper_cylinder``: TM010 of a copper cylinder cavity with conformal
  metal (curved surface impedance) at Courant factor 0.5. Reference: the
  closed form with the wall loss.
"""

from __future__ import annotations

import math

import numpy as np

import lightsim as ls
from lightsim import resonance

C0 = 299792458.0
UM = 1e-6
LAM = 1.55 * UM


def _medium(name, eps):
    return ls.Medium(name, eps=eps)


def _ring(res, sim, probe, comp, fmin, fmax):
    """Resonances of a probe record after the sources end. The record is
    differenced first (a dipole pulse leaves a static charge whose field
    would otherwise dominate it) and multiplied by exp(-g t) with
    g = 2 pi fmax / 4000: harmonic inversion rejects modes whose fitted decay
    is negative, which a lossless mode's can be by rounding; the window adds
    g to every decay and leaves the frequencies as they are."""
    t, s = res.time_series(probe, comp)
    t = np.asarray(t, dtype=float)
    s = np.asarray(s, dtype=float).reshape(len(t), -1)[:, 0]
    ds = np.diff(s)
    dt = float(t[1] - t[0])
    g = 2 * math.pi * fmax / 4000.0
    ds = ds * np.exp(-g * (t[1:] - t[0]))
    return resonance.harminv(ds, dt, fmin, fmax, t_start=resonance.source_end_time(sim), t0=float(t[0]))


# -- slab mode index ---------------------------------------------------------

SLAB_T = 0.22 * UM
N_SI, N_OX = 3.476, 1.444
SLAB_NGUESS = 2.1  # E normal to the slab (TM slab mode) near 1.55 um
SLAB_K = 2 * math.pi * SLAB_NGUESS / LAM


def slab_exact(k: float = SLAB_K, t: float = SLAB_T, n1: float = N_SI, n2: float = N_OX) -> float:
    """Effective index of the fundamental TM mode (E normal to the slab) of a
    symmetric slab at propagation constant ``k``: solve
    tan(kap t / 2) = (n1^2 / n2^2) gam / kap for the frequency."""

    def f(k0):
        n = k / k0
        kap = k0 * math.sqrt(max(n1 * n1 - n * n, 0.0))
        gam = k0 * math.sqrt(max(n * n - n2 * n2, 0.0))
        return math.tan(kap * t / 2) - (n1 * n1 / (n2 * n2)) * gam / kap

    lo, hi = k / (n1 * 0.999999), k / (n2 * 1.000001)
    # bisection on the first branch (kap t / 2 < pi / 2)
    a, b = lo, hi
    fa = f(a)
    for _ in range(200):
        m = 0.5 * (a + b)
        if m * math.sqrt(n1 * n1 - (k / m) ** 2) * t / 2 >= math.pi / 2:
            b = m
            continue
        fm = f(m)
        if (fm > 0) == (fa > 0):
            a, fa = m, fm
        else:
            b = m
    k0 = 0.5 * (a + b)
    return k / k0


def slab_mode(mesh: dict, lx: float = 4e-9):
    """``lx``: length of the periodic cell along the guide (a few cells of
    ``lx / 4`` set by an override, so that the discretisation along the guide
    adds less than 1e-5 to the index)."""
    half = 1.6 * UM
    sim = ls.Simulation(min=(0.0, -half), max=(lx, half), mesh=mesh, run_time=0.25e-12, dimensions=2, polarization="te", background="SiO2")
    sim.set_boundaries(x=(ls.Bloch(SLAB_K), ls.Bloch(SLAB_K)), y=(ls.PML(), ls.PML()))
    sim.add_structure(ls.Box((-1.0, -SLAB_T / 2, -1.0), (1.0, SLAB_T / 2, 1.0)), "Si")
    f0 = C0 / (LAM * SLAB_NGUESS / slab_exact())
    sim.add_source(ls.PointDipole((lx / 2, 0.031 * UM, 0.5), "Ey", ls.GaussianPulse(f0, 0.15 * f0)))
    sim.add_monitor(ls.ProbeMonitor("p", (lx / 2, -0.047 * UM, 0.5), ("Ey",)))

    def outputs(res):
        rs = _ring(res, sim, "p", "Ey", 0.8 * f0, 1.2 * f0)
        r = min(rs, key=lambda r: abs(r.freq - f0))
        return C0 * SLAB_K / (2 * math.pi * r.freq)

    return sim, outputs


def slab_override(lx: float = 4e-9):
    """The override that fixes the cells along the guide (x) of ``slab_mode``."""
    return [((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), (lx / 4, 1.0, 1.0))]


# -- ring resonance ----------------------------------------------------------

RING_R, RING_W = 1.5 * UM, 0.45 * UM


def ring(mesh: dict):
    half = RING_R + RING_W / 2 + 1.0 * UM
    sim = ls.Simulation(min=(-half, -half), max=(half, half), mesh=mesh, run_time=1.2e-12, dimensions=2, polarization="te", background="SiO2")
    sim.set_boundaries(x=(ls.PML(), ls.PML()), y=(ls.PML(), ls.PML()))
    n = 160
    ro, ri = RING_R + RING_W / 2, RING_R - RING_W / 2
    outer = [(ro * math.cos(2 * math.pi * k / n), ro * math.sin(2 * math.pi * k / n)) for k in range(n)]
    sim.add_structure(ls.Cylinder((0, 0, 0), ro, 2.0, "z"), "Si")
    sim.add_structure(ls.Cylinder((0, 0, 0), ri, 2.0, "z"), "SiO2")
    del outer
    f0 = C0 / LAM
    sim.add_source(ls.PointDipole((RING_R + 0.05 * UM, 0.02 * UM, 0.5), "Ex", ls.GaussianPulse(f0, 0.12 * f0)))
    sim.add_source(ls.PointDipole((0.03 * UM, RING_R - 0.04 * UM, 0.5), "Ey", ls.GaussianPulse(f0, 0.12 * f0), name="s2"))
    sim.add_monitor(ls.ProbeMonitor("p", (-RING_R + 0.06 * UM, 0.11 * UM, 0.5), ("Ex",)))

    def outputs(res):
        # the clockwise and counter-clockwise modes are degenerate on the
        # ring and on a mesh with its symmetry; a mesh without it (an
        # adaptive one) splits them by up to 2e-3, and the line nearest f0
        # is then one of the pair: the mean of the pair (the lines within
        # 0.5 % of it, the two strongest) is the resonance of the ring
        rs = _ring(res, sim, "p", "Ex", 0.9 * f0, 1.1 * f0)
        rs = [r for r in rs if r.freq / (2 * r.decay + 1e-300) * math.pi > 200]
        r0 = min(rs, key=lambda r: abs(r.freq - f0))
        pair = sorted((r for r in rs if abs(r.freq / r0.freq - 1) < 5e-3), key=lambda r: -abs(r.amplitude))[:2]
        return float(np.mean([r.freq for r in pair]))

    return sim, outputs


# -- grating transmission ----------------------------------------------------

GR_P, GR_T = 0.62 * UM, 0.22 * UM


def grating(mesh: dict):
    lam = np.array([1.45, 1.50, 1.55, 1.60, 1.65]) * UM
    freqs = (C0 / lam).tolist()
    top, bot = 1.6 * UM, -1.4 * UM
    sim = ls.Simulation(min=(0.0, bot), max=(GR_P, top), mesh=mesh, run_time=0.35e-12, dimensions=2, polarization="te")
    sim.set_boundaries(x=(ls.PERIODIC, ls.PERIODIC), y=(ls.PML(), ls.PML()))
    sim.add_structure(ls.Box((-1.0, -10.0, -1.0), (1.0, 0.0, 1.0)), "SiO2")
    sim.add_structure(ls.Box((0.25 * GR_P, 0.0, -1.0), (0.75 * GR_P, GR_T, 1.0)), "Si")
    f0 = C0 / LAM
    sim.add_source(ls.PlaneWave(axis=1, position=1.2 * UM, direction="-", polarization="Ex", signal=ls.GaussianPulse(f0, 0.25 * f0)))
    sim.add_monitor(ls.FluxMonitor("t", 1, -0.9 * UM, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), freqs))

    def outputs(res):
        return [float(v) for v in res.flux("t")]

    return sim, outputs


# -- patch antenna resonance -------------------------------------------------

PATCH_L, PATCH_W, SUB_H, SUB_EPS = 29.0e-3, 38.0e-3, 1.6e-3, 4.4


def patch(mesh: dict):
    """Resonance of the patch's first mode (along its length), excited by a
    vertical dipole under one radiating edge, read at a probe under the other."""
    a = 40e-3
    sim = ls.Simulation(min=(-a, -a, -SUB_H - 4e-3), max=(a, a, 22e-3), mesh=mesh, run_time=12e-9)
    sim.add_medium(_medium("fr4", SUB_EPS))
    sim.add_structure(ls.Box((-1.0, -1.0, -1.0), (1.0, 1.0, -SUB_H)), "pec")
    sim.add_structure(ls.Box((-30e-3, -36e-3, -SUB_H), (30e-3, 36e-3, 0.0)), "fr4")
    sim.add_structure(ls.Box((-PATCH_L / 2, -PATCH_W / 2, 0.0), (PATCH_L / 2, PATCH_W / 2, 35e-6)), "pec")
    f0 = 2.45e9
    sim.add_source(ls.PointDipole((-PATCH_L / 2 + 2e-3, 0.0, -SUB_H / 2), "Ez", ls.GaussianPulse(f0, 0.5 * f0)))
    sim.add_monitor(ls.ProbeMonitor("p", (PATCH_L / 2 - 2.5e-3, 3e-3, -SUB_H / 2), ("Ez",)))

    def outputs(res):
        # the strongest line of the band around the first mode (the closest
        # line to f0 can be another, weaker mode on a coarse mesh)
        rs = _ring(res, sim, "p", "Ez", 0.8 * f0, 1.25 * f0)
        rs = [r for r in rs if r.freq * math.pi / (r.decay + 1e-300) > 5]
        return max(rs, key=lambda r: abs(r.amplitude)).freq

    return sim, outputs


# -- probe-fed patch with metal sheets and a lumped port ------------------------

def rf_patch(mesh: dict):
    """The patch of ``rf_patch.py`` (zero-thickness PEC sheets for the patch
    and the ground, a 50 ohm probe): the frequency of the minimum of |S11|."""
    import rf_patch as rp

    sim = rp.build(mesh)
    return sim, rp.outputs


# -- copper cylinder cavity (curved conformal metal) ---------------------------

CYL_A = 10e-3
CYL_F010 = 2.404825557695773 * C0 / (2 * math.pi * CYL_A)
CYL_SIGMA = 5.8e7


def cylinder_reference(sigma: float = CYL_SIGMA) -> float:
    """TM010 of the cylinder with a surface impedance on its side wall (the
    end walls are perfect conductors): the closed form lowered by
    f / (2 Q), Q = a / delta."""
    delta = math.sqrt(2 / (2 * math.pi * CYL_F010 * 4e-7 * math.pi * sigma))
    return CYL_F010 * (1 - delta / (2 * CYL_A))


def copper_cylinder(mesh: dict, periods: float = 120.0):
    """TM010 of a copper cylinder cavity (radius 10 mm, axis off the region's
    centre, 3 mm of copper around it; the end walls are the region's PEC
    faces, 4 mm apart): the geometry of the validation case
    ``rf_cylinder_cavity_q`` with conformal metal (the surface impedance on
    the cut surface) at Courant factor 0.5. Output: the resonance frequency
    (harmonic inversion of a probe record). Reference: the closed form with
    the wall loss (``cylinder_reference``)."""
    from lightsim import rf

    xy, d = CYL_A + 3e-3, 4e-3
    c = (0.37e-3, -0.21e-3)
    sim = ls.Simulation(min=(-xy, -xy, 0.0), max=(xy, xy, d), mesh=mesh, run_time=periods / CYL_F010)
    sim.set_boundaries(x=ls.PEC_WALL, y=ls.PEC_WALL, z=ls.PEC_WALL)
    sim.courant = 0.5
    sim.shutoff = None
    sim.add_structure(ls.Box((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)), rf.Metal("copper", conductivity=CYL_SIGMA, band=(CYL_F010 / 1.5, CYL_F010 * 1.5), conformal=True))
    sim.add_structure(ls.Cylinder((c[0], c[1], d / 2), CYL_A, 1.0, "z"), "vacuum")
    sim.add_source(ls.PointDipole((c[0] + 0.13e-3, c[1] + 0.07e-3, d / 2), "Ez", ls.GaussianPulse(CYL_F010, CYL_F010 / 20)))
    sim.add_monitor(ls.ProbeMonitor("p", (c[0] + 0.31 * CYL_A, c[1] - 0.17 * CYL_A, d / 2), ("Ez",)))

    def outputs(res):
        rs = _ring(res, sim, "p", "Ez", 0.97 * CYL_F010, 1.03 * CYL_F010)
        return max(rs, key=lambda r: abs(r.amplitude)).freq

    return sim, outputs


DEVICES = {"slab_mode": slab_mode, "ring": ring, "grating": grating, "patch": patch, "rf_patch": rf_patch, "copper_cylinder": copper_cylinder}
