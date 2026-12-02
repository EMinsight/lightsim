"""lightsim.rf: lumped ports, metals, port modes and antenna quantities (quick
checks; the physics validation is `lightsim validate --case rf_`)."""
import os

import numpy as np
import pytest

import lightsim as ls
from lightsim import rf

DEVICE = os.environ.get("LIGHTSIM_DEVICE", "cpu")


def dipole(h=10e-3, mono=False):
    zlo = 0.0 if mono else -0.2
    sim = ls.Simulation(min=[-0.15, -0.15, zlo], max=[0.15, 0.15, 0.2], mesh=ls.UniformMesh(h), run_time=15e-9)
    if mono:
        sim.set_boundaries(z=[ls.PEC_WALL, ls.PML(12)])
    sim.add_medium(rf.Metal("wire"))
    if not mono:
        sim.add_structure(ls.Box([0, 0, -0.075], [0, 0, -0.01]), "wire")
    sim.add_structure(ls.Box([0, 0, 0.01], [0, 0, 0.075]), "wire")
    z1 = 0.0 if mono else -0.01
    freqs = np.linspace(0.8e9, 1.1e9, 7)
    sim.add_port(rf.LumpedPort("feed", [0, 0, z1], [0, 0, 0.01], "z", freqs, signal=ls.GaussianPulse(0.95e9, 0.6e9)))
    return sim


def test_dipole_port_power_balance_and_monopole():
    sim = dipole()
    sim.add_monitor(ls.FarFieldMonitor("ff", [-0.1, -0.1, -0.15], [0.1, 0.1, 0.15], [0.95e9], np.linspace(0, np.pi, 19), [0.0]))
    res = sim.run(device=DEVICE)
    p = rf.port(res, "feed")
    assert p["excited"] and np.all(np.isfinite(p["z"]))
    # lossless: everything accepted at the port is radiated
    assert abs(rf.radiation_efficiency(res, "ff")[0] - 1) < 2e-3
    assert 1.5 < rf.antenna(res, "ff")["max_directivity"][0] < 1.8
    zm = rf.input_impedance(dipole(mono=True).run(device=DEVICE), "feed")
    np.testing.assert_allclose(zm, p["z"] / 2, rtol=1e-3)


def test_s_matrix_of_two_ports_is_reciprocal():
    sim = ls.Simulation(min=[-0.06, -0.06, -0.06], max=[0.06, 0.06, 0.06], mesh=ls.UniformMesh(5e-3), run_time=6e-9)
    sim.add_medium(rf.Metal("wire"))
    for x in (-0.02, 0.02):
        sim.add_structure(ls.Box([x, 0, -0.04], [x, 0, -0.005]), "wire")
        sim.add_structure(ls.Box([x, 0, 0.005], [x, 0, 0.04]), "wire")
    sig = ls.GaussianPulse(2e9, 1.5e9)
    f = np.linspace(1.5e9, 2.5e9, 5)
    sim.add_port(rf.LumpedPort("a", [-0.02, 0, -0.005], [-0.02, 0, 0.005], "z", f, signal=sig))
    sim.add_port(rf.LumpedPort("b", [0.02, 0, -0.005], [0.02, 0, 0.005], "z", f, excite=False))
    freqs, S = rf.s_matrix(sim, device=DEVICE)
    np.testing.assert_allclose(S[:, 0, 1], S[:, 1, 0], rtol=2e-3, atol=1e-4)
    assert np.all(np.abs(S) <= 1.0 + 1e-6)


def test_coax_port_mode():
    ra, rb, d = 1e-3, 2.3e-3, 0.125e-3
    r = rb + 6 * d
    sim = ls.Simulation(min=[0, -r, -r], max=[4 * d, r, r], mesh=ls.UniformMesh(d), run_time=1e-12)
    sim.set_boundaries(x=ls.PEC_WALL, y=ls.PEC_WALL, z=ls.PEC_WALL)
    cyl = lambda rad: ls.Cylinder([2 * d, 0, 0], rad, length=8 * d, axis="x")  # noqa: E731
    sim.add_structure(cyl(rb + 3 * d), rf.Metal("outer"))
    sim.add_structure(cyl(rb), ls.Medium("air"))
    sim.add_structure(cyl(ra), rf.Metal("inner"))
    m = rf.tem_mode(sim, "x", 2 * d, [0, -r, -r], [0, r, r], [0, 0, 0], 1e9)
    za = 376.730313412 / (2 * np.pi) * np.log(rb / ra)
    assert m["conductors"] >= 2 and abs(m["neff"] - 1) < 1e-6  # (the PEC walls count as a grounded conductor)
    assert abs(m["z0"] / za - 1) < 0.08  # staircased circles: first order in the step


def test_tem_mode_losses_stripline():
    """Stripline of infinite width (a sheet midway between two ground walls, periodic sides): the losses of the
    perturbation method are exact on the grid; a lossy metal's mode is that of a perfect one."""
    h, w, d, f, sig_c, eps_r, tand = 0.5e-3, 2e-3, 0.05e-3, 10e9, rf.COPPER, 2.2, 1e-3
    sig_d = 2 * np.pi * f * 8.8541878128e-12 * eps_r * tand
    sim = ls.Simulation(min=[0, -w / 2, 0], max=[4 * d, w / 2, 2 * h], mesh=ls.UniformMesh(d), run_time=1e-12)
    sim.set_boundaries(x=ls.PERIODIC, y=ls.PERIODIC, z=ls.PEC_WALL)
    sim.add_structure(ls.Box([-1, -1, -1], [1, 1, 1]), ls.Medium("diel", eps=eps_r, sigma=sig_d))
    sim.add_metal_sheet(rf.MetalSheet("z", h, min=[-1, -1, h], max=[1, 1, h]))
    box = ([0, -w / 2, 0], [0, w / 2 - d, 2 * h])  # (the port box stops one node before the periodic end)
    m = rf.tem_mode(sim, "x", 2 * d, box[0], box[1], [0, 0, h], f, conductivity=sig_c)
    eta = 376.730313412 / np.sqrt(eps_r)
    rs = rf.surface_resistance(sig_c, f)
    np.testing.assert_allclose(m["z0"], eta * h / (2 * (w - d)), rtol=1e-6)
    np.testing.assert_allclose(m["alpha_conductor"], rs / (eta * h), rtol=1e-6)
    np.testing.assert_allclose(m["alpha_dielectric"], sig_d * eta / 2, rtol=1e-4)
    np.testing.assert_allclose(m["alpha"], m["alpha_conductor"] + m["alpha_dielectric"], rtol=1e-3)
    assert m["z0_complex"][0] > m["z0"]  # (the internal inductance of the conductors)
    lossy = ls.Simulation(min=[0, -1e-3, 0], max=[4 * d, 1e-3, 1e-3], mesh=ls.UniformMesh(d), run_time=1e-12)
    lossy.set_boundaries(x=ls.PERIODIC, y=ls.PEC_WALL, z=ls.PEC_WALL)
    lossy.add_structure(ls.Box([-1, -0.2e-3, 0.3e-3], [1, 0.2e-3, 0.7e-3]), rf.Metal("inner", conductivity=1e5, band=(1e9, 20e9)))
    perfect = ls.Simulation(**{k: getattr(lossy, k) for k in ("min", "max", "mesh", "run_time", "boundaries")})
    perfect.add_structure(ls.Box([-1, -0.2e-3, 0.3e-3], [1, 0.2e-3, 0.7e-3]), rf.Metal("inner"))
    args = ("x", 2 * d, [0, -1e-3, 0], [0, 1e-3, 1e-3], [0, 0, 0.5e-3], f)
    assert rf.tem_mode(lossy, *args)["z0"] == rf.tem_mode(perfect, *args)["z0"]


def test_builders_validate():
    with pytest.raises(ValueError):
        rf.LumpedPort("p", [0, 0, 0], [0, 0, 1e-3], "z", [1e9])  # excited without a signal
    sheet = rf.MetalSheet("z", 0.0, min=[-1, -1, 0], max=[1, 1, 0], conductivity=rf.COPPER, thickness=35e-6)
    assert sheet["thickness"] == 35e-6
    assert rf.Metal("cu", rf.COPPER)["pec"] is True
    np.testing.assert_allclose(rf.skin_depth(rf.COPPER, 1e9), 2.09e-6, rtol=1e-2)
