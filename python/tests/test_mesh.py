"""Geometry-aware mesh, mesh report and adaptive refinement (CPU)."""

import json
import os

import numpy as np
import pytest

import lightsim as ls

DEVICE = os.environ.get("LIGHTSIM_DEVICE", "cpu")
UM = 1e-6


def coupler(mesh):
    sim = ls.Simulation(min=(-1 * UM, -1.5 * UM, -0.6 * UM), max=(1 * UM, 1.5 * UM, 0.8 * UM), mesh=mesh, run_time=1e-13)
    sim.add_structure(ls.Box((-2 * UM, -2 * UM, -2 * UM), (2 * UM, 2 * UM, 0)), "SiO2")
    sim.add_structure(ls.Box((-2 * UM, -0.55 * UM, 0), (2 * UM, -0.05 * UM, 0.22 * UM)), "Si")
    sim.add_structure(ls.Box((-2 * UM, 0.05 * UM, 0), (2 * UM, 0.55 * UM, 0.22 * UM)), "Si")
    return sim


def test_geometry_mesh_dict():
    m = ls.GeometryMesh(frequency=1e10, feature_cells=4, refine=[("y", 0, 1e-6, 1e-8)], lines=([0.1], [], []))
    assert m["type"] == "geometry" and abs(m["wavelength"] - 299792458.0 / 1e10) < 1e-12
    assert m["refine"][0] == {"axis": "y", "min": 0.0, "max": 1e-6, "step": 1e-8}
    with pytest.raises(ValueError):
        ls.GeometryMesh()


def test_report_and_gap():
    sim = coupler(ls.GeometryMesh(1.55 * UM))
    r = sim.mesh_report()
    assert r.mesh_type == "geometry" and r.cells == np.prod([a["cells"] for a in r.axes])
    assert r.worst_grading <= 1.3 + 1e-9
    assert any(x["rule"] == "feature" and x["detail"].startswith("gap") for x in r.reasons)
    # the gap faces at y = +-50 nm sit at cell centres, mirror symmetric
    y = np.array(r.nodes("y"))
    assert np.allclose(y, -y[::-1], atol=1e-21)
    for f in (-0.05 * UM, 0.05 * UM):
        i = np.searchsorted(y, f)
        assert abs(0.5 * (y[i - 1] + y[i]) - f) < 1e-6 * (y[i] - y[i - 1])
    assert "time step" in str(r) and r.dt > 0
    x, h, rules = r.steps("z")
    assert len(x) == len(h) == len(rules) == r.axes[2]["cells"]


def test_auto_mesh_unchanged_by_report():
    sim = coupler(ls.AutoMesh(1.55 * UM))
    g0 = [np.asarray(a) for a in sim.grid()]
    r = sim.mesh_report()
    assert r.mesh_type == "auto"
    g1 = [np.asarray(a) for a in sim.grid()]
    for a, b in zip(g0, g1):
        assert np.array_equal(a, b)


def test_adaptive_flux_2d():
    # transmission through a thin high-index film at normal incidence (2-D)
    lam = 1.0 * UM
    f0 = 299792458.0 / lam
    sim = ls.Simulation(min=(0.0, -1.5 * UM), max=(0.1 * UM, 1.5 * UM), mesh=ls.GeometryMesh(lam, 8), run_time=80e-15, dimensions=2, polarization="te")
    sim.set_boundaries(x=(ls.PERIODIC, ls.PERIODIC), y=(ls.PML(), ls.PML()))
    sim.add_structure(ls.Box((-1.0, -0.06 * UM, -1.0), (1.0, 0.06 * UM, 1.0)), "Si")
    sim.add_source(ls.PlaneWave(axis=1, position=1.0 * UM, direction="-", polarization="Ex", signal=ls.GaussianPulse(f0, 0.3 * f0)))
    sim.add_monitor(ls.FluxMonitor("t", 1, -1.0 * UM, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), [f0]))
    res = sim.run_adaptive(lambda r: r.flux("t"), tolerance=0.02, max_passes=4, device=DEVICE)
    assert len(res.passes) >= 2
    cells = [p["cells"] for p in res.passes]
    assert all(b > a for a, b in zip(cells, cells[1:]))
    assert res.passes[-1]["error_estimate"] is not None
    assert res.mesh["type"] == "geometry" and res.mesh["refine"]
    # the final mesh is a usable mesh dict
    sim.mesh = res.mesh
    assert sim.mesh_report().cells == cells[-1]
    json.dumps(res.passes)


def test_rf_sheets_ports_and_closed_bodies():
    from lightsim import rf

    mm = 1e-3
    st = 1.524 * mm
    sim = ls.Simulation(min=(-50 * mm, -50 * mm, -20 * mm), max=(50 * mm, 50 * mm, 40 * mm), mesh=ls.GeometryMesh(frequency=3e9), run_time=1e-9)
    sim.add_medium(ls.Medium("sub", eps=3.38))
    sim.add_structure(ls.Box((-30 * mm, -30 * mm, 0), (30 * mm, 30 * mm, st)), "sub")
    sim.add_metal_sheet(rf.MetalSheet("z", 0.0, min=(-30 * mm, -30 * mm, 0), max=(30 * mm, 30 * mm, 0), name="ground"))
    sim.add_metal_sheet(rf.MetalSheet("z", st, min=(-16 * mm, -20 * mm, st), max=(16 * mm, 20 * mm, st), name="patch"))
    sim.add_port(rf.LumpedPort("probe", (-6.1 * mm, 0.3 * mm, 0), (-6.1 * mm, 0.3 * mm, st), "z", [2.4e9], signal=ls.GaussianPulse(2.4e9, 1e9)))
    rep = sim.mesh_report()
    x, y, z = (np.asarray(rep.nodes(a)) for a in "xyz")
    # a line on each sheet plane and through the probe; the substrate (between
    # two sheets) is a layer of the feature rule
    for v, n in ((0.0, z), (st, z), (-6.1 * mm, x), (0.3 * mm, y)):
        assert np.min(np.abs(n - v)) < 1e-12, v
    assert np.sum((z > 1e-12) & (z < st - 1e-12)) >= 2
    # thirds rule at the patch edge x = 16 mm: no line on it, one a third of a cell inside
    i = np.searchsorted(x, 16 * mm)
    h = x[i] - x[i - 1]
    assert abs((16 * mm - x[i - 1]) / h - 1 / 3) < 1e-6
    assert rep.worst_grading <= 1.3 + 1e-9

    # a cavity in a copper body (surface impedance): a line on each wall, no skin band
    a, b, c = 22.86e-3, 10.16e-3, 30e-3
    cav = ls.Simulation(min=(-3 * mm, -3 * mm, -3 * mm), max=(a + 3 * mm, b + 3 * mm, c + 3 * mm), mesh=ls.GeometryMesh(frequency=10e9), run_time=1e-9)
    cav.set_boundaries(x=ls.PEC_WALL, y=ls.PEC_WALL, z=ls.PEC_WALL)
    cav.add_structure(ls.Box((-6 * mm,) * 3, (a + 6 * mm, b + 6 * mm, c + 6 * mm)), rf.Metal("cu", rf.COPPER))
    cav.add_structure(ls.Box((0, 0, 0), (a, b, c)), ls.Medium("air"))
    rep = cav.mesh_report()
    for v, axis in ((0.0, "x"), (a, "x"), (b, "y"), (c, "z")):
        assert np.min(np.abs(np.asarray(rep.nodes(axis)) - v)) < 1e-12
    rules = {r["rule"] for r in rep.reasons}
    assert "surface impedance" in rules and "skin depth" not in rules
    assert rep.min_step > 1e-4


def test_adaptive_check_pass():
    lam = 1.0 * UM
    f0 = 299792458.0 / lam
    sim = ls.Simulation(min=(0.0, -1.5 * UM), max=(0.1 * UM, 1.5 * UM), mesh=ls.GeometryMesh(lam, 8), run_time=80e-15, dimensions=2, polarization="te")
    sim.set_boundaries(x=(ls.PERIODIC, ls.PERIODIC), y=(ls.PML(), ls.PML()))
    sim.add_structure(ls.Box((-1.0, -0.06 * UM, -1.0), (1.0, 0.06 * UM, 1.0)), "Si")
    sim.add_source(ls.PlaneWave(axis=1, position=1.0 * UM, direction="-", polarization="Ex", signal=ls.GaussianPulse(f0, 0.3 * f0)))
    sim.add_monitor(ls.FluxMonitor("t", 1, -1.0 * UM, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), [f0]))
    res = sim.run_adaptive(lambda r: r.flux("t"), tolerance=0.05, max_passes=6, check_factor=1.5, device=DEVICE)
    # converged through a check pass: the last pass is the uniformly refined
    # one; an earlier check pass, if any, did not confirm (the loop went on)
    assert res.converged and res.passes[-1]["check"]
    assert all(p["error_estimate"] >= 0.05 for p in res.passes[:-1] if p["check"])
    assert "check pass" in res.stopped
    no = sim.run_adaptive(lambda r: r.flux("t"), tolerance=0.05, max_passes=6, check_factor=None, device=DEVICE)
    assert not any(p["check"] for p in no.passes)


def test_adaptive_ringdown_on_a_resonance():
    # a 2-D slab resonator ringing after a dipole pulse: the indicator field
    # from the ring-down (no source near field in it)
    lam = 1.0 * UM
    f0 = 299792458.0 / lam
    sim = ls.Simulation(min=(-0.8 * UM, -0.8 * UM), max=(0.8 * UM, 0.8 * UM), mesh=ls.GeometryMesh(lam, 8), run_time=0.3e-12, dimensions=2, polarization="te")
    sim.set_boundaries(x=(ls.PEC_WALL, ls.PEC_WALL), y=(ls.PEC_WALL, ls.PEC_WALL))
    sim.add_structure(ls.Box((-0.3 * UM, -0.2 * UM, -1.0), (0.3 * UM, 0.2 * UM, 1.0)), "Si")
    sim.add_source(ls.PointDipole((0.03 * UM, 0.02 * UM, 0.5), "Ey", ls.GaussianPulse(f0, 0.3 * f0)))
    sim.add_monitor(ls.ProbeMonitor("p", (-0.11 * UM, 0.07 * UM, 0.5), ("Ey",)))

    def peak(r):
        t, s = r.time_series("p", "Ey")
        s = np.asarray(s, float).ravel()
        s = s[len(s) // 3:] * np.hanning(len(s) - len(s) // 3)
        dt = float(t[1] - t[0])
        fs = np.linspace(0.7 * f0, 1.3 * f0, 3001)
        return float(fs[np.argmax(np.abs(np.exp(2j * np.pi * np.outer(fs, np.arange(len(s)) * dt)) @ s))])

    res = sim.run_adaptive(peak, tolerance=1e-3, max_passes=3, ringdown=True, check_factor=None, device=DEVICE)
    assert len(res.passes) >= 2 and res.passes[1]["cells"] > res.passes[0]["cells"]
    # a source that never ends leaves no ring-down
    cw = ls.Simulation(**{**sim.__dict__, "sources": []})
    cw.add_source(ls.PointDipole((0.03 * UM, 0.02 * UM, 0.5), "Ey", ls.ContinuousWave(f0, 0.3 * f0)))
    with pytest.raises(Exception, match="ring-down"):
        cw.run_adaptive(peak, max_passes=2, ringdown=True, device=DEVICE)


def test_time_step_rules():
    # a silicon block in oxide: "graded" counts the neighbours of the
    # smallest cells, "media" the permittivity of every sample
    sim = ls.Simulation(min=(-0.8 * UM, -0.8 * UM, -0.5 * UM), max=(0.8 * UM, 0.8 * UM, 0.5 * UM), mesh=ls.GeometryMesh(1.55 * UM, 10), run_time=1e-13, background="SiO2")
    sim.add_structure(ls.Box((-0.3 * UM, -0.25 * UM, -0.11 * UM), (0.3 * UM, 0.25 * UM, 0.11 * UM)), "Si")
    base = sim.mesh_report()
    assert base.time_step_rule == "smallest_cells" and base.time_step_note is None
    assert base.dt == pytest.approx(base.dt_smallest, rel=1e-12)
    assert base.dt_media >= base.dt_graded >= base.dt_smallest * (1 - 1e-12)
    assert "time_step_rule" not in sim.to_dict()
    for rule, want in (("graded", base.dt_graded), ("media", base.dt_media)):
        sim.time_step_rule = rule
        r = sim.mesh_report()
        assert r.time_step_rule == rule and r.dt == pytest.approx(want, rel=1e-12)
        assert sim.to_dict()["time_step_rule"] == rule
        assert sim.time_info()[0] == pytest.approx(want, rel=1e-12)
    assert base.dt_media > 1.2 * base.dt_smallest
    # a dispersive medium: the rule gives way to the default
    sim.add_medium(ls.Medium("lor", eps=2.0, poles=[ls.Lorentz(1.0, 2e15, 1e13)]))
    sim.add_structure(ls.Box((-0.2 * UM, -0.2 * UM, 0.5 * UM), (0.2 * UM, 0.2 * UM, 0.6 * UM)), "lor")
    r = sim.mesh_report()
    assert r.time_step_rule == "smallest_cells" and "dispersive" in r.time_step_note
    with pytest.raises(ValueError):
        ls.Simulation(min=(0, 0, 0), max=(1, 1, 1), mesh=ls.UniformMesh(0.1), run_time=1.0, time_step_rule="exact")
