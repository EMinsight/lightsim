"""Time-step stability on graded and snapped meshes.

    PYTHONPATH=python:benchmarks/mesh python3 benchmarks/mesh/cfl.py eig [--out results/cfl_eig.jsonl]
    PYTHONPATH=python:benchmarks/mesh python3 benchmarks/mesh/cfl.py long --device cpu|cuda:0 [--steps 100000] [--out ...]

``eig``: the exact largest stable time step of the discrete Yee operator on
small meshes, against the formula lightsim uses
(``dt = courant / (c sqrt(sum_a 1 / dmin_a^2))``, ``dmin_a`` the smallest
cell along axis ``a``). The semi-discrete system is
``dE/dt = C_H H``, ``dH/dt = -C_E E`` (vacuum, c = 1), with ``C_E`` built on
the primal spacings and ``C_H`` on the dual spacings exactly as the update
does (``Grid::inv_primal``, ``Grid::inv_dual``). Leapfrog is stable for
``dt < 2 / sqrt(lambda_max)``, ``lambda_max`` the largest eigenvalue of
``C_H C_E`` (real and non-negative: the operator is symmetric in the
cell-volume inner product). PEC walls (tangential E zero on the faces).

``long --cases own``: the same on geometry meshes with their own boundaries
(a microstrip on a PEC wall, the probe-fed patch of ``rf_patch.py`` with its
sheets, a cavity in a copper body with a surface impedance, gold electrodes
with skin bands, the wire/film/strip scene graded 2.0).

``long``: runs from a broadband start (a dipole pulse whose band reaches the
grid's highest frequencies, plus the rounding noise of single precision) at
the step the code picks, for 1e5 or more steps, in closed PEC boxes and with
CPML, and checks that the field energy does not grow after the source.
``--rule graded|media`` runs them at the step of an opt-in time-step rule
(``Simulation.time_step_rule``); ``--cases rules`` takes the scenes of
``rules``.

``rules``: the opt-in time-step rules against the exact largest stable step:
vacuum meshes (``eig``'s, rule ``graded``) and scenes with dielectrics on
geometry meshes in a PEC box (rule ``media``; the exact step of
``M_eps^{-1} C_H C_E`` with the permittivity of every E sample as the
update uses it, read with ``material_cut``). Both rules must stay below the
exact step (margin >= 1); their gain is their step over the default's.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time

import numpy as np

UM = 1e-6


# -- meshes ------------------------------------------------------------------

def graded(n_fine, h, g, n_coarse_max, length=None):
    """Nodes: ``n_fine`` cells of ``h``, then cells growing by ``g`` (up to
    ``n_coarse_max`` of them)."""
    c = [h] * n_fine
    for _ in range(n_coarse_max):
        c.append(c[-1] * g)
    return np.concatenate([[0.0], np.cumsum(c)])


def meshes():
    h = 1.0
    out = {}
    u = np.arange(11.0)
    out["uniform"] = (u, u[:10], u[:9])
    for g in (1.1, 1.3, 1.5, 2.0):
        x = graded(2, h, g, 9)
        out[f"graded {g}"] = (x, graded(2, h, g, 8), graded(2, h, g, 7))
        # fine cells of the three axes at opposite ends (they never meet)
        out[f"graded {g}, fine cells apart"] = (x, x[-1] - graded(2, h, g, 9)[::-1], graded(2, h, g, 7))
    # a sliver: a 0.05 cell between cells of 1
    s = np.concatenate([np.arange(0.0, 5.0), [4.05], np.arange(5.05, 10.06)])
    out["sliver 0.05 between 1"] = (s, np.arange(10.0), np.arange(9.0))
    # thirds rule at a metal edge: lines h/3 inside and 2h/3 outside, h = 0.3,
    # graded to 1 on both sides
    left = 4.0 - np.cumsum([0.3 * 1.3**k for k in range(5)])[::-1]
    t = np.concatenate([[0.0, 1.0, 2.0], left[left > 2.2], [4.0, 4.3], 4.3 + np.cumsum([0.3 * 1.3**k for k in range(1, 6)])])
    out["thirds rule, h 0.3 graded 1.3"] = (t, np.arange(10.0), np.arange(9.0))
    return out


# -- the discrete operator -----------------------------------------------------

def yee_operator(x, y, z):
    """``C_H C_E`` on the interior E unknowns of a PEC box (scipy sparse)."""
    import scipy.sparse as sp

    nodes = [np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)]
    n = [len(v) - 1 for v in nodes]
    d = [np.diff(v) for v in nodes]  # primal
    dd = [np.concatenate([[d[a][0]], 0.5 * (d[a][1:] + d[a][:-1]), [d[a][-1]]]) for a in range(3)]  # dual at nodes

    # E_a lives at (half along a, integer along the others); tangential to a
    # wall when an integer index sits on that wall: those are fixed at zero
    def e_shape(a):
        return tuple(n[b] if b == a else n[b] + 1 for b in range(3))

    def h_shape(a):
        return tuple(n[b] + 1 if b == a else n[b] for b in range(3))

    e_idx, h_idx = {}, {}
    cnt = 0
    for a in range(3):
        for ijk in np.ndindex(e_shape(a)):
            if any((ijk[b] == 0 or ijk[b] == n[b]) for b in range(3) if b != a):
                continue
            e_idx[(a, ijk)] = cnt
            cnt += 1
    ne = cnt
    cnt = 0
    for a in range(3):
        for ijk in np.ndindex(h_shape(a)):
            h_idx[(a, ijk)] = cnt
            cnt += 1
    nh = cnt
    # C_E: H_a(face) = -(d_b E_c - d_c E_b), (a, b, c) cyclic, primal spacings
    rows, cols, vals = [], [], []
    for (a, ijk), r in h_idx.items():
        b, c = (a + 1) % 3, (a + 2) % 3
        for (comp, along, sgn) in ((c, b, -1.0), (b, c, 1.0)):
            for step, s2 in ((1, 1.0), (0, -1.0)):
                q = list(ijk)
                q[along] += step
                key = (comp, tuple(q))
                if key in e_idx:
                    rows.append(r)
                    cols.append(e_idx[key])
                    vals.append(sgn * s2 / d[along][ijk[along]])
    CE = sp.csr_matrix((vals, (rows, cols)), shape=(nh, ne))
    # C_H: E_a(edge) = d_b H_c - d_c H_b, dual spacings at the edge's nodes
    rows, cols, vals = [], [], []
    for (a, ijk), r in e_idx.items():
        b, c = (a + 1) % 3, (a + 2) % 3
        for (comp, along, sgn) in ((c, b, 1.0), (b, c, -1.0)):
            for step, s2 in ((0, 1.0), (-1, -1.0)):
                q = list(ijk)
                q[along] += step
                key = (comp, tuple(q))
                if key in h_idx:
                    rows.append(r)
                    cols.append(h_idx[key])
                    vals.append(sgn * s2 / dd[along][ijk[along]])
    CH = sp.csr_matrix((vals, (rows, cols)), shape=(ne, nh))
    return CH @ CE


def lambda_max(A):
    import scipy.sparse.linalg as sla

    v = sla.eigs(A, k=1, which="LM", return_eigenvectors=False, tol=1e-10, maxiter=20000)
    return float(np.max(np.abs(np.real(v))))  # (the sign depends on the orientation convention)


def cmd_eig(out):
    for name, (x, y, z) in meshes().items():
        A = yee_operator(x, y, z)
        lam = lambda_max(A)
        dt_exact = 2.0 / math.sqrt(lam)
        dmin = [np.diff(v).min() for v in (x, y, z)]
        dt_formula = 1.0 / math.sqrt(sum(1.0 / m**2 for m in dmin))
        row = dict(mesh=name, unknowns=A.shape[0], worst_ratio=float(max(max((np.diff(v)[1:] / np.diff(v)[:-1]).max(), (np.diff(v)[:-1] / np.diff(v)[1:]).max()) for v in (x, y, z))),
                   dt_exact=dt_exact, dt_formula=dt_formula, dt_code=0.99 * dt_formula, margin=dt_exact / (0.99 * dt_formula))
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


# -- opt-in time-step rules -------------------------------------------------------

# scenes with dielectrics on geometry meshes (PEC box), for the rule "media"
RULE_SCENES = ("silicon block in oxide", "silicon wire and nitride film, graded 2.0", "silicon slab in air, node faces")


def rule_scene(name):
    import lightsim as ls

    if name == "silicon block in oxide":
        sim = ls.Simulation(min=(-0.8 * UM, -0.8 * UM, -0.5 * UM), max=(0.8 * UM, 0.8 * UM, 0.5 * UM), mesh=ls.GeometryMesh(1.55 * UM, 10), run_time=1.0, background="SiO2")
        sim.add_structure(ls.Box((-0.3 * UM, -0.25 * UM, -0.11 * UM), (0.3 * UM, 0.25 * UM, 0.11 * UM)), "Si")
    elif name == "silicon wire and nitride film, graded 2.0":
        sim = ls.Simulation(min=(-0.6 * UM, -0.6 * UM, -0.4 * UM), max=(0.6 * UM, 0.6 * UM, 0.6 * UM), mesh=ls.GeometryMesh(1.0 * UM, 12, grading=2.0), run_time=1.0)
        sim.add_structure(ls.Box((-2 * UM, -0.2 * UM, -0.11 * UM), (2 * UM, 0.2 * UM, 0.11 * UM)), "Si")
        sim.add_structure(ls.Box((-2 * UM, -2 * UM, 0.2 * UM), (2 * UM, 2 * UM, 0.24 * UM)), "Si3N4")
    elif name == "silicon slab in air, node faces":
        sim = ls.Simulation(min=(-0.2 * UM, -0.2 * UM, -0.6 * UM), max=(0.2 * UM, 0.2 * UM, 0.6 * UM), mesh=ls.GeometryMesh(1.55 * UM, 14, face_lines="node"), run_time=1.0)
        sim.add_structure(ls.Box((-1, -1, -0.11 * UM), (1, 1, 0.11 * UM)), "Si")
    else:
        raise SystemExit(f"unknown scene {name}")
    sim.set_boundaries(x=ls.PEC_WALL, y=ls.PEC_WALL, z=ls.PEC_WALL)
    return sim


def eps_of_samples(sim):
    """Permittivity of every E sample as the update uses it: per component a
    [nx, ny, nz] array (``material_cut`` plane by plane along z)."""
    from lightsim import _core

    x, y, z = (np.asarray(v) for v in sim.grid())
    nz = len(z) - 1
    js = sim.to_json()
    eps = [np.zeros((len(x) - 1, len(y) - 1, nz)) for _ in range(3)]
    for k in range(nz):
        c = _core.material_cut(js, 2, k)
        for a in range(3):
            eps[a][:, :, k] = np.asarray(c["eps"][a])
    return (x, y, z), eps


def media_operator(nodes, eps):
    """``M_eps^{-1} C_H C_E`` on the interior E unknowns of a PEC box."""
    import scipy.sparse as sp

    x, y, z = nodes
    A = yee_operator(x, y, z)
    n = [len(v) - 1 for v in nodes]
    inv = []
    for a in range(3):
        shape = tuple(n[b] if b == a else n[b] + 1 for b in range(3))
        for ijk in np.ndindex(shape):
            if any((ijk[b] == 0 or ijk[b] == n[b]) for b in range(3) if b != a):
                continue
            inv.append(1.0 / eps[a][min(ijk[0], n[0] - 1), min(ijk[1], n[1] - 1), min(ijk[2], n[2] - 1)])
    return sp.diags(np.asarray(inv)) @ A


def cmd_rules(out):
    import lightsim as ls

    c0 = 299792458.0
    rows = []
    for name, (x, y, z) in meshes().items():
        sc = 0.05 * UM
        sim = ls.Simulation(min=(0, 0, 0), max=(x[-1] * sc, y[-1] * sc, z[-1] * sc), mesh=ls.ExplicitMesh(x * sc, y * sc, z * sc), run_time=1.0)
        sim.set_boundaries(x=ls.PEC_WALL, y=ls.PEC_WALL, z=ls.PEC_WALL)
        lam = lambda_max(yee_operator(x * sc, y * sc, z * sc))
        rows.append((name, "vacuum", sim, 2.0 / (c0 * math.sqrt(lam)), int(yee_operator(x, y, z).shape[0])))
    for name in RULE_SCENES:
        sim = rule_scene(name)
        nodes, eps = eps_of_samples(sim)
        A = media_operator(nodes, eps)
        lam = lambda_max(A)
        rows.append((name, "dielectrics", sim, 2.0 / (c0 * math.sqrt(lam)), int(A.shape[0])))
    for name, kind, sim, dt_exact, unknowns in rows:
        rep = sim.mesh_report()
        q = sim.courant
        row = dict(scene=name, kind=kind, unknowns=unknowns, cells=rep.cells, worst_ratio=rep.worst_grading, dt_exact=dt_exact,
                   dt_default=rep.dt_smallest / q, dt_graded=rep.dt_graded / q, dt_media=rep.dt_media / q,
                   margin_default=dt_exact * q / rep.dt_smallest, margin_graded=dt_exact * q / rep.dt_graded, margin_media=dt_exact * q / rep.dt_media,
                   gain_graded=rep.dt_graded / rep.dt_smallest, gain_media=rep.dt_media / rep.dt_smallest)
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


# -- long runs -----------------------------------------------------------------

# geometry meshes of the radio-frequency and multiscale work, each with its
# own boundaries (`boundary` "own"): sheets, ports, surface-impedance bodies,
# skin bands, the strict grading of the second shift
OWN = ("microstrip", "patch", "copper cavity", "electrodes gold", "geometry scene 2.0")


def own_case(name):
    import lightsim as ls
    from lightsim import rf

    if name == "microstrip":
        hs, w = 0.794e-3, 2.46e-3
        sim = ls.Simulation(min=[0, -6 * w, 0], max=[2e-3, 6 * w, 12 * hs], mesh=ls.GeometryMesh(frequency=20e9), run_time=1.0)
        sim.set_boundaries(x=ls.PERIODIC, y=ls.PMC_WALL, z=[ls.PEC_WALL, ls.PMC_WALL])
        sim.add_medium(ls.Medium("sub", eps=2.2))
        sim.add_structure(ls.Box([-1, -1, -1], [1, 1, hs]), "sub")
        sim.add_metal_sheet(rf.MetalSheet("z", hs, min=[-1, -w / 2, hs], max=[1, w / 2, hs], name="strip"))
        lo, hi = (0, -6 * w, 0), (2e-3, 6 * w, 12 * hs)
    elif name == "patch":
        import rf_patch

        # (with its probe: an excited lumped port, a resistive E update)
        sim = rf_patch.build(ls.GeometryMesh(frequency=3e9))
        lo, hi = (-60e-3, -60e-3, -10e-3), (60e-3, 60e-3, 10e-3)
    elif name == "copper cavity":
        a, b, c, w = 22.86e-3, 10.16e-3, 30e-3, 3e-3
        sim = ls.Simulation(min=[-w] * 3, max=[a + w, b + w, c + w], mesh=ls.GeometryMesh(frequency=10e9), run_time=1.0)
        sim.set_boundaries(x=ls.PEC_WALL, y=ls.PEC_WALL, z=ls.PEC_WALL)
        sim.add_structure(ls.Box([-2 * w] * 3, [a + 2 * w, b + 2 * w, c + 2 * w]), rf.Metal("cu", rf.COPPER, band=(5e9, 15e9)))
        sim.add_structure(ls.Box([0, 0, 0], [a, b, c]), ls.Medium("air"))
        lo, hi = (0.0, 0.0, 0.0), (a, b, c)
    elif name == "electrodes gold":
        sim = ls.Simulation(min=(-60 * UM, -60 * UM, -10 * UM), max=(60 * UM, 60 * UM, 20 * UM), mesh=ls.GeometryMesh(frequency=100e9), run_time=1.0)
        sim.set_boundaries(x=ls.PML(), y=ls.PML(), z=ls.PML())
        sim.add_medium(ls.Medium("ln_rf", eps=(44.0, 28.0, 28.0)))
        sim.add_medium(ls.Medium("gold_rf", eps=1.0, sigma=4.1e7))
        sim.add_structure(ls.Box((-1, -1, -1), (1, 1, -4.7 * UM)), "Si")
        sim.add_structure(ls.Box((-1, -1, -4.7 * UM), (1, 1, 0.0)), "SiO2")
        sim.add_structure(ls.Box((-1, -1, 0.0), (1, 1, 0.6 * UM)), "ln_rf")
        for y0, y1 in ((-5 * UM, 5 * UM), (10 * UM, 40 * UM), (-40 * UM, -10 * UM)):
            sim.add_structure(ls.Box((-1, y0, 0.6 * UM), (1, y1, 1.4 * UM)), "gold_rf")
        lo, hi = (-60 * UM, -60 * UM, -10 * UM), (60 * UM, 60 * UM, 20 * UM)
    elif name == "geometry scene 2.0":
        sim = ls.Simulation(min=(-0.6 * UM, -0.6 * UM, -0.4 * UM), max=(0.6 * UM, 0.6 * UM, 0.6 * UM), mesh=ls.GeometryMesh(1.0 * UM, 12, grading=2.0), run_time=1.0)
        sim.set_boundaries(x=ls.PML(), y=ls.PML(), z=ls.PML())
        sim.add_structure(ls.Box((-2 * UM, -0.2 * UM, -0.11 * UM), (2 * UM, 0.2 * UM, 0.11 * UM)), "Si")
        sim.add_structure(ls.Box((-2 * UM, -2 * UM, 0.2 * UM), (2 * UM, 2 * UM, 0.24 * UM)), "Si3N4")
        sim.add_structure(ls.Box((-0.3 * UM, -0.5 * UM, 0.4 * UM), (0.3 * UM, -0.3 * UM, 0.45 * UM)), "pec")
        lo, hi = (-0.6 * UM, -0.6 * UM, -0.4 * UM), (0.6 * UM, 0.6 * UM, 0.6 * UM)
    else:
        raise SystemExit(f"unknown case {name}")
    return sim, lo, hi


def long_case(name, boundary, steps, rule="smallest_cells"):
    import lightsim as ls

    ms = meshes()
    if boundary == "own":
        sim, lo, hi = own_case(name)
    elif name in RULE_SCENES:
        sim = rule_scene(name)
        lo, hi = tuple(sim.min), tuple(sim.max)
    elif name == "geometry scene":
        mesh = ls.GeometryMesh(1.0 * UM, 12, feature_cells=3)
        lo, hi = (-0.6 * UM, -0.6 * UM, -0.4 * UM), (0.6 * UM, 0.6 * UM, 0.6 * UM)
    else:
        x, y, z = ms[name]
        sc = 0.05 * UM
        mesh = ls.ExplicitMesh(x * sc, y * sc, z * sc)
        lo, hi = (0.0, 0.0, 0.0), (x[-1] * sc, y[-1] * sc, z[-1] * sc)
    if boundary != "own" and name not in RULE_SCENES:
        sim = ls.Simulation(min=lo, max=hi, mesh=mesh, run_time=1.0)
    sim.time_step_rule = rule
    if boundary == "own":
        pass
    elif boundary == "pec":
        sim.set_boundaries(x=(ls.PEC_WALL, ls.PEC_WALL), y=(ls.PEC_WALL, ls.PEC_WALL), z=(ls.PEC_WALL, ls.PEC_WALL))
    else:
        sim.set_boundaries(x=(ls.PML(), ls.PML()), y=(ls.PML(), ls.PML()), z=(ls.PML(), ls.PML()))
    if name == "geometry scene":
        # a silicon wire, a thin nitride film and a PEC strip (thirds rule)
        sim.add_structure(ls.Box((-2 * UM, -0.2 * UM, -0.11 * UM), (2 * UM, 0.2 * UM, 0.11 * UM)), "Si")
        sim.add_structure(ls.Box((-2 * UM, -2 * UM, 0.2 * UM), (2 * UM, 2 * UM, 0.24 * UM)), "Si3N4")
        sim.add_structure(ls.Box((-0.3 * UM, -0.5 * UM, 0.4 * UM), (0.3 * UM, -0.3 * UM, 0.45 * UM)), "pec")
    rep = sim.mesh_report()
    dt = rep.dt
    fmax = 1.0 / (2.0 * dt)  # Nyquist of the time step: the pulse reaches the top of the grid's band
    c = [0.5 * (a + b) for a, b in zip(lo, hi)]
    sim.add_source(ls.PointDipole((c[0] + 0.013 * UM, c[1] - 0.007 * UM, c[2] + 0.005 * UM), "Ez", ls.GaussianPulse(0.3 * fmax, 0.3 * fmax)))
    sim.add_source(ls.PointDipole((c[0] - 0.021 * UM, c[1] + 0.011 * UM, c[2] - 0.009 * UM), "Ex", ls.GaussianPulse(0.45 * fmax, 0.35 * fmax), name="s2"))
    sim.add_monitor(ls.EnergyMonitor("u", lo, hi, interval=max(1, steps // 2000)))
    sim.run_time = steps * dt
    return sim, rep


def cmd_long(device, steps, out, cases, rule="smallest_cells"):
    for name in cases:
        for bnd in (("own",) if name in OWN else ("pec", "pml")):
            sim, rep = long_case(name, bnd, steps, rule)
            t = time.time()
            res = sim.run(device=device)
            sec = time.time() - t
            tt, u = (np.asarray(v) for v in res.energy("u"))
            st = res.stats
            n = len(u)
            # after the sources (first 5 %): the energy must not grow
            ref = u[int(0.05 * n): int(0.15 * n)].max()
            late = u[int(0.9 * n):].max()
            row = dict(mesh=name, boundary=bnd, device=device, backend=st.get("backend"), steps=st["steps"], dt=rep.dt, rule=rep.time_step_rule, dt_default=rep.dt_smallest, cells_total=rep.cells_total, worst_ratio=rep.worst_grading,
                       min_step=rep.min_step, min_step_reason=rep.min_step_reason,
                       energy_early=float(ref), energy_late=float(late), growth=float(late / ref) if ref > 0 else None, finite=bool(np.isfinite(u).all()), seconds=sec, host=platform.machine())
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["eig", "long", "rules"])
    p.add_argument("--rule", default="smallest_cells", choices=["smallest_cells", "graded", "media"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--cases", default="graded 2.0,sliver 0.05 between 1,thirds rule, h 0.3 graded 1.3,geometry scene")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    here = os.path.join(os.path.dirname(__file__), "results")
    if a.cmd == "eig":
        cmd_eig(a.out or os.path.join(here, "cfl_eig.jsonl"))
    elif a.cmd == "rules":
        cmd_rules(a.out or os.path.join(here, "cfl_rules.jsonl"))
    else:
        cases = [c for c in a.cases.split(";") if c] if ";" in a.cases else ["graded 2.0", "sliver 0.05 between 1", "thirds rule, h 0.3 graded 1.3", "geometry scene"]
        if a.cases == "own":
            cases = list(OWN)
        if a.cases == "rules":
            cases = list(RULE_SCENES) + ["graded 2.0", "sliver 0.05 between 1", "thirds rule, h 0.3 graded 1.3"]
        cmd_long(a.device, a.steps, a.out or os.path.join(here, f"cfl_long_{a.device.replace(':', '')}.jsonl"), cases, a.rule)


if __name__ == "__main__":
    main()
