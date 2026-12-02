"""Electro-optic pipeline (lightsim.electro_optic, native lightsim-eo)."""

import math
import os

import pytest

eo = pytest.importorskip("lightsim.electro_optic")
DEVICE = os.environ.get("LIGHTSIM_DEVICE", "cpu")


def test_litao3_from_the_library():
    c = eo.crystal("LiTaO3", 1.55e-6)
    assert c["n_o"] == pytest.approx(2.1189, abs=1e-4) and c["n_e"] == pytest.approx(2.1227, abs=1e-4)
    assert c["eps_static"] == [41.1, 41.1, 43.0]
    assert eo.crystal("LiTaO3", 1.55e-6, (2.0, 2.1))["n_e"] == 2.1


def test_r22_modulator_needs_off_diagonal_terms():
    c = eo.crystal("LiNbO3", 1.55e-6)
    no, ne = c["n_o"], c["n_e"]
    eps = [[no * no, 0, 0], [0, no * no, 0], [0, 0, ne * ne]]
    e = 1e7
    exact, linear, diag = eo.perturbed_eps(c["r"], eps, eo.cut("x-cut-z-prop"), [0.0, e, 0.0])
    n1, n2 = eo.plane_wave_indices(exact)
    r22 = c["r"][1][1]
    assert math.isclose(n1, (1 / no**2 + r22 * e) ** -0.5, rel_tol=1e-12)
    assert math.isclose(n2, (1 / no**2 - r22 * e) ** -0.5, rel_tol=1e-12)
    d1, d2 = eo.plane_wave_indices(diag)
    assert d1 == pytest.approx(d2, abs=1e-15)  # the diagonal-only treatment misses it


def test_pipeline_phase_shifter():
    spec = {
        "wavelength": 1.55e-6,
        "device": eo.tfln(two_arms=False, gap=3e-6, ground_width=6e-6, box_thickness=2e-6, substrate=2e-6, air=4e-6, width_top=1.0e-6, sidewall=70, metal_thickness=0.4e-6, rib_size=40e-9, metal_size=120e-9, max_size=1.5e-6),
        "rf": {"route": "fem-2d", "drive": {"signal": 1.0, "ground1": 0.0}},
        "waveguides": [{"name": "wg", "window": [-1.65e-6, -1e-6, 1.65e-6, 1.6e-6], "mesh_size": 0.12e-6, "refine": [[["rib1"], 30e-9]]}],
        "checks": {"resolve_voltage": 10.0, "diagonal_only": True},
    }
    r = eo.run(spec)
    w = r["waveguides"]["wg"]
    assert 1.8 < w["neff"] < 2.0
    assert 2.0 < w["VpiL_single_arm_Vcm"] < 3.2
    assert abs(w["resolve"]["symmetric_rel_diff"]) < 1e-4


def test_gradient_matches_finite_difference():
    dev = dict(two_arms=False, gap=3e-6, ground_width=6e-6, box_thickness=2e-6, substrate=2e-6, air=4e-6, width_top=1.0e-6, sidewall=70, metal_thickness=0.4e-6, rib_size=40e-9, metal_size=120e-9, max_size=1.5e-6)
    g = eo.tfln_gradient(dev)
    assert g["dn_dv"] == pytest.approx(g["dn_dv_overlap"], rel=3e-4)
    assert set(g["gradients"]) == {"gap", "rib_width", "slab"}


def test_validation_cases_cpu():
    for name, passed, summary in eo.validate("eo_bulk"):
        assert passed, summary


def test_dft_fields_per_component_lattices():
    """A plane wave in vacuum recorded by a DFT monitor: dft_fields puts each
    component on its own Yee lattice, and the pipeline reads it back."""
    import lightsim as ls

    f0 = 3e14
    sim = ls.Simulation(min=(0, 0, 0), max=(0.2e-6, 0.2e-6, 2e-6), mesh=ls.UniformMesh(0.05e-6), run_time=60e-15)
    sim.set_boundaries(x=ls.PERIODIC, y=ls.PERIODIC)
    sim.add_source(ls.PlaneWave(2, 0.3e-6, "+", "Ex", ls.GaussianPulse(f0, 0.2 * f0), name="pw"))
    sim.add_monitor(ls.DFTMonitor("box", (0, 0, 1.0e-6), (0.2e-6, 0.2e-6, 1.2e-6), [f0]))
    res = sim.run(device=DEVICE)
    _, S = res.source_spectrum("pw", monitor="box")
    d = eo.dft_fields(res, sim, "box", S)[0]
    nx, ny, nz = len(d["Ex_x"]), len(d["Ex_y"]), len(d["Ex_z"])
    assert len(d["Ex"]) == nx * ny * nz
    # E_x sits half a cell off the nodes along x, E_z half a cell along z
    assert abs((d["Ex_x"][0] - d["Ey_x"][0]) - 0.025e-6) < 1e-12 or abs((d["Ey_x"][0] - d["Ex_x"][0]) - 0.025e-6) < 1e-12
    assert abs(d["Ez_z"][0] - d["Ex_z"][0]) > 1e-9
    ex = abs(complex(d["Ex"][0], d["Ex_im"][0]))
    assert 0.8 < ex < 1.2, ex  # about the unit amplitude of the incident wave
