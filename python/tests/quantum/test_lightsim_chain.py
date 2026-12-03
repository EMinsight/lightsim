"""End to end through lightsim's inverse design: design density -> lightsim
(FDTD, 2.5-D effective index) -> S[m, n, k] -> a quantum figure of merit in
lightsim.quantum -> dL/dS -> lightsim's adjoint -> dL/d(density). The
gradient along a random density direction is compared with central finite
differences of the whole chain.

lightsim's reverse engine differentiates the discrete simulation exactly, so
the agreement is limited by the finite difference only. Skipped when
lightsim is not installed. CPU by default (``LIGHTSIM_DEVICE=cuda:0`` for a
GPU).
"""

import os
import time

import numpy as np
import pytest

ls = pytest.importorskip("lightsim")
from lightsim import eim, invdes  # noqa: E402
from lightsim.spec import C0, Box, Medium, um  # noqa: E402

from lightsim.quantum import diff as D  # noqa: E402

DEVICE = os.environ.get("LIGHTSIM_DEVICE", "cpu")
LAM = 1.55 * um
F0 = C0 / LAM


@pytest.fixture(scope="module")
def coupler():
    """A 2 x 2 coupler design region between two waveguides, three
    wavelengths (the planar fixture of lightsim's own inverse-design tests)."""
    n_si = eim.slab_neff(3.476, 220e-9, LAM, 1.444)
    n_bg = 1.444
    sim = invdes.planar_simulation([0, -1.9 * um], [6.4 * um, 1.9 * um], LAM, n_bg, n_si, steps_per_wavelength=14, run_time=500e-15, shutoff=1e-7)
    sim.add_medium(Medium("core", n=n_si))
    for y in (-0.8 * um, 0.8 * um):
        sim.add_structure(Box([-5 * um, y - 0.25 * um, -1], [12 * um, y + 0.25 * um, 1]), "core")
    freqs = C0 / (np.array([1.53, 1.55, 1.57]) * um)

    def port(name, x, y, d):
        return invdes.port_mode(sim, name, 0, x, [x, y - 0.75 * um, 0], [x, y + 0.75 * um, 1 * um], F0, d, "te")

    ports = [port("i1", 1 * um, -0.8 * um, "+"), port("i2", 1 * um, 0.8 * um, "+"), port("o1", 5.4 * um, -0.8 * um, "-"), port("o2", 5.4 * um, 0.8 * um, "-")]
    des = invdes.Design.effective_index([2 * um, -1.4 * um], [4.4 * um, 1.4 * um], n_bg, n_si, pixel=50e-9, filter_radius=120e-9)
    prob = invdes.SMatrixProblem(sim, des.grids(), ports[:2], ports[2:], freqs, devices=DEVICE, engine="reverse")
    rho = des.random(seed=1, mean=0.5, amplitude=0.4)
    rng = np.random.default_rng(0)
    d = invdes.filter_density(rng.standard_normal(rho.shape), invdes.conic_kernel(4))
    d /= np.abs(d).max()
    return dict(prob=prob, des=des, rho=rho, beta=4.0, d=d)


def _chain(coupler, fom, h=0.01):
    obj = D.objective(fom)
    inv = invdes.InverseDesign(coupler["prob"], coupler["des"], objective=obj)
    rho, beta, d = coupler["rho"], coupler["beta"], coupler["d"]
    t0 = time.time()
    val, grad, _ = inv.value_and_grad(rho, beta)
    t1 = time.time()
    dl = float(np.sum(grad * d))

    def central(step):
        return (obj(inv.s_matrix(rho + step * d, beta))[0] - obj(inv.s_matrix(rho - step * d, beta))[0]) / (2 * step)

    f1, f2 = central(h), central(h / 2)
    fd = (4 * f2 - f1) / 3  # Richardson: removes the O(h^2) error of the central difference
    print(
        f"value {val:.6f}  dL adjoint {dl:.8f}  central difference h {f1:.8f} (rel {abs(dl - f1) / abs(f1):.1e}), "
        f"h/2 {f2:.8f} (rel {abs(dl - f2) / abs(f2):.1e}), Richardson {fd:.8f} (rel {abs(dl - fd) / abs(fd):.1e})  "
        f"({t1 - t0:.1f} s value+gradient)"
    )
    return val, dl, fd


def test_two_mode_squeezer_fidelity_through_lightsim(coupler):
    """Squeezed vacua +r, -r into the coupler; fidelity of the two outputs
    with a two-mode squeezed vacuum (the state a 50:50 coupler makes)."""
    r = 0.5
    t = D.Tape()
    target = np.real(t.vacuum(2).two_mode_squeeze(0, 1, r, 0.0).cov.value)
    _, dl, fd = _chain(coupler, D.gaussian_state_fom(target, squeezing=[r, -r]))
    assert abs(dl - fd) < 1e-3 * abs(fd)


def test_heralded_squeezed_photon_through_lightsim(coupler):
    """A squeezed vacuum and a vacuum into the coupler; one photon heralded
    at output 2 (number-resolving, 90 % efficient); fidelity of output 1 with
    the squeezed single photon S(r)|1> times the square root of the heralding
    probability."""
    r = 0.6
    d = 60
    a = np.diag(np.sqrt(np.arange(1, d)), 1)
    w, v = np.linalg.eigh(1j * 0.5 * r * (a @ a - a.T @ a.T))
    s1 = ((v * np.exp(-1j * w)) @ v.conj().T)[:, 1][:10]
    s1 /= np.linalg.norm(s1)
    fom = D.heralded_state_fom(s1, {1: 1}, [10], squeezing=[r, 0.0], herald_efficiency=0.9, probability_weight=0.5)
    _, dl, fd = _chain(coupler, fom)
    assert abs(dl - fd) < 1e-3 * abs(fd)


def test_two_photon_coincidence_through_lightsim(coupler):
    """Two single photons; probability that both leave in different outputs
    (the Hong-Ou-Mandel coincidence, via the differentiable permanent)."""

    def fom(t, S):
        A = t.transition_amplitudes(S, [[1, 1]], [[1, 1]])
        return A.abs2().sum().real

    _, dl, fd = _chain(coupler, fom)
    assert abs(dl - fd) < 1e-3 * abs(fd)
