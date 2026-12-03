"""Cross-checks of the differentiable layer against MrMustard (Xanadu), the
reference for differentiable Gaussian and Fock simulation: state vectors,
density matrices and heralded states, and gradients from MrMustard's
TensorFlow backend against lightsim.quantum's tape.

MrMustard is a test-time reference only (never a runtime dependency). Its
last release on PyPI, 0.7.3, needs Python < 3.12 and TensorFlow; the tests
are skipped without it. Conventions agree: hbar = 2, ``Sgate(r, phi)``,
``Dgate(x, y)`` with ``alpha = x + i y``, ``BSgate(theta, phi)``.
"""

import numpy as np
import pytest

mm = pytest.importorskip("mrmustard")
tf = pytest.importorskip("tensorflow")
from mrmustard import math as mmath  # noqa: E402

mmath.change_backend("tensorflow")
from mrmustard.lab import Attenuator, BSgate, Dgate, Sgate, Vacuum  # noqa: E402

from lightsim.quantum import diff as D  # noqa: E402


def _bs(theta, phi):
    return np.array([[np.cos(theta), -np.exp(-1j * phi) * np.sin(theta)], [np.exp(1j * phi) * np.sin(theta), np.cos(theta)]])


def test_state_vector_of_a_three_mode_circuit():
    cut = [8, 8, 8]
    st = Vacuum(3) >> Sgate(r=[0.5, -0.3, 0.2], phi=[0.1, 0.0, 1.0]) >> Dgate(x=[0.2, 0.0, -0.1], y=[0.0, 0.3, 0.1])
    st = st >> BSgate(theta=0.7, phi=0.3)[0, 1] >> BSgate(theta=1.1, phi=-0.4)[1, 2]
    k_mm = np.array(st.ket(cut)).reshape(-1)
    t = D.Tape()
    s = t.vacuum(3)
    for i, (r, ph) in enumerate(zip([0.5, -0.3, 0.2], [0.1, 0.0, 1.0])):
        s = s.squeeze(i, r, ph)
    for i, a in enumerate([0.2, 0.3j, -0.1 + 0.1j]):
        s = s.displace(i, a)
    s = s.beamsplitter(0, 1, 0.7, 0.3).beamsplitter(1, 2, 1.1, -0.4)
    k_lq = s.fock_ket(cut).value.reshape(-1)
    ph = np.vdot(k_lq, k_mm)
    ph /= abs(ph)
    assert np.max(np.abs(k_lq * ph - k_mm)) < 1e-12


def test_density_matrix_of_a_lossy_state():
    cut = [6, 6]
    st = Vacuum(2) >> Sgate(r=[0.6, 0.2], phi=[0.0, 0.5]) >> Dgate(x=[0.1, -0.2], y=[0.2, 0.0]) >> BSgate(theta=0.6, phi=0.2) >> Attenuator([0.8, 0.6])
    dm_mm = np.array(st.dm(cut))  # [k0, k1, b0, b1]
    dm_mm = dm_mm.reshape(36, 36)
    t = D.Tape()
    s = t.vacuum(2).squeeze(0, 0.6, 0.0).squeeze(1, 0.2, 0.5).displace(0, 0.1 + 0.2j).displace(1, -0.2)
    s = s.beamsplitter(0, 1, 0.6, 0.2).loss(0, 0.8).loss(1, 0.6)
    dm_lq = s.fock_dm(cut).value
    assert np.max(np.abs(dm_lq - dm_mm)) < 1e-12


def _mm_grad(build, variables):
    with tf.GradientTape() as tape:
        val = build()
    return float(val), [np.array(g) for g in tape.gradient(val, variables)]


def test_gradient_of_a_lossy_photon_number_probability():
    sg = Sgate(r=[0.6, 0.0], phi=[0.0, 0.0], r_trainable=True)
    bs = BSgate(theta=0.7, phi=0.3, theta_trainable=True)
    at = Attenuator(0.8, modes=[1], transmissivity_trainable=True)

    def build():
        rho = (Vacuum(2) >> sg >> bs >> at).dm([6, 6])
        return tf.math.real(rho[1, 2, 1, 2])

    v_mm, (g_r, g_th, g_eta) = _mm_grad(build, [sg.r.value, bs.theta.value, at.transmissivity.value])
    t = D.Tape()
    r, th, eta = t.var(0.6), t.var(0.7), t.var(0.8)
    s = t.vacuum(2).squeeze(0, r).beamsplitter(0, 1, th, 0.3).loss(1, eta)
    P = s.pnr_probability([1, 2])
    gr, gth, geta = (x.real for x in t.grad(P, [r, th, eta]))
    assert abs(P.item().real - v_mm) < 1e-14
    for a, b in ((gr, g_r[0]), (gth, g_th), (geta, np.ravel(g_eta)[0])):
        assert abs(a - b) < 1e-10 * max(1.0, abs(b))


def test_gradient_of_a_heralded_state_fidelity():
    """Squeezed vacuum split on a coupler, one photon heralded: fidelity of
    the other output with a target, and its derivative with respect to the
    squeezing and the coupler angle, against MrMustard (large cutoff so
    that its truncated normalisation is exact to 1e-12)."""
    target = np.zeros(10, complex)
    target[1], target[3] = 0.9, 0.3 + 0.2j
    target /= np.linalg.norm(target)
    sg = Sgate(r=[0.5, 0.0], phi=[0.2, 0.0], r_trainable=True)
    bs = BSgate(theta=0.4, phi=0.0, theta_trainable=True)
    big = np.zeros(40, complex)
    big[:10] = target

    def build():
        rho = (Vacuum(2) >> sg >> bs >> Attenuator(0.9, modes=[0])).dm([40, 2])
        rs = rho[:, 1, :, 1]
        num = tf.math.real(tf.einsum("i,ij,j->", tf.constant(big.conj()), rs, tf.constant(big)))
        return num / tf.math.real(tf.linalg.trace(rs))

    v_mm, (g_r, g_th) = _mm_grad(build, [sg.r.value, bs.theta.value])
    t = D.Tape()
    r, th = t.var(0.5), t.var(0.4)
    s = t.vacuum(2).squeeze(0, r, 0.2).beamsplitter(0, 1, th, 0.0).loss(0, 0.9)
    h = s.heralded({1: 1}, target, [10])
    gr, gth = (x.real for x in t.grad(h["fidelity"], [r, th]))
    assert abs(h["fidelity"].item().real - v_mm) < 1e-11
    assert abs(gr - g_r[0]) < 1e-9 and abs(gth - g_th) < 1e-9


def test_matrix_gradient_contracts_to_the_parameter_gradient():
    """The gradient with respect to the complex transfer matrix, contracted
    with dT/dtheta of a lossy coupler, equals MrMustard's derivative with
    respect to the coupler angle (it checks the matrix gradient that lightsim
    consumes against an independent autodiff)."""
    eta, theta, phi = 0.85, 0.5, 0.3
    sg = Sgate(r=[0.4, -0.3], phi=[0.0, 0.0])
    bs = BSgate(theta=theta, phi=phi, theta_trainable=True)

    def build():
        rho = (Vacuum(2) >> sg >> bs >> Attenuator([eta, eta])).dm([5, 5])
        return tf.math.real(rho[2, 1, 2, 1] + 0.5 * rho[0, 3, 0, 3])

    _, (g_th,) = _mm_grad(build, [bs.theta.value])
    t = D.Tape()
    T = t.var(np.sqrt(eta) * _bs(theta, phi))
    s = t.vacuum(2).squeeze(0, 0.4).squeeze(1, -0.3).passive([0, 1], T)
    L = (s.pnr_probability([2, 1]) + 0.5 * s.pnr_probability([0, 3])).real
    gT = t.grad(L, T)
    dT = np.sqrt(eta) * np.array([[-np.sin(theta), -np.exp(-1j * phi) * np.cos(theta)], [np.exp(1j * phi) * np.cos(theta), -np.sin(theta)]])
    assert abs(np.real(np.sum(np.conj(gT) * dT)) - g_th) < 1e-10
