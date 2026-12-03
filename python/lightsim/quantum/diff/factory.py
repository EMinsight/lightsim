"""GKP qubits and magic-state distillation: Pauli rates, the 15-to-1
protocol and the realised SUM gate."""

from __future__ import annotations

import numpy as np

import json

from .. import _core


gkp_pauli_error = _core.gkp_pauli_error


def distill_counts(protocol="15-to-1"):
    """Locations of a distillation circuit: (T gates, preparations, measurements, CNOTs)."""
    return _core.distill_circuit(protocol)[2]


def distill_analyse(rates, protocol="15-to-1"):
    """Acceptance, output error, accepted Paulis and derivatives (dict) for the
    flat rate vector (t, prep, meas, cnot_x x3 per CNOT, cnot_z x3 per CNOT)."""
    return json.loads(_core.distill_analyse([float(x) for x in rates], protocol))


def distill_monte_carlo(rates, samples, seed=1, protocol="15-to-1"):
    return json.loads(_core.distill_monte_carlo([float(x) for x in rates], int(samples), int(seed), protocol))


def uniform_rates(p_t, p_prep=0.0, p_meas=0.0, cnot_x=(0.0, 0.0, 0.0), cnot_z=(0.0, 0.0, 0.0), protocol="15-to-1"):
    """Flat rate vector with the same rates at every location of a kind."""
    nt, npr, nm, nc = distill_counts(protocol)
    return np.concatenate([np.full(nt, p_t), np.full(npr, p_prep), np.full(nm, p_meas), np.tile(cnot_x, nc), np.tile(cnot_z, nc)])


def sum_gate_channel(t, U1, U2, r, eta_squeezers=1.0):
    """Realised GKP SUM gate from two passive 2 x 2 blocks (complex, lossy,
    e.g. S-matrices from lightsim) around single-mode squeezers of strength
    ``r`` (Bloch-Messiah; the ideal SUM has U1, U2 real rotations and
    ``r = asinh(1/2)``, squeezing -r and +r): returns ``(X, Y)`` (4 x 4
    quadrature map and added noise) of the channel on (control, target)."""
    X1, X2 = t.realify(U1), t.realify(U2)
    eye = np.eye(4)
    Y1 = eye - X1 @ X1.T
    Y2 = eye - X2 @ X2.T
    rv = t.lift(r)
    # squeeze mode 0 by -r (x antisqueezed... see sum_gate_ideal), mode 1 by +r: x scales e^{+r}, e^{-r}
    er, emr = rv.exp(), (-rv).exp()
    z = t.var(np.zeros((1, 1)))
    Sq = t.blocks([[er, z, z, z], [z, emr, z, z], [z, z, emr, z], [z, z, z, er]])
    ys = (1.0 - eta_squeezers) * eye
    X = X2 @ (Sq @ X1) * (eta_squeezers ** 0.5)
    Y = X2 @ ((Sq @ Y1 @ Sq.T) * eta_squeezers + ys) @ X2.T + Y2
    return X, Y


def sum_gate_ideal():
    """Bloch-Messiah of the SUM gate x_t += x_c, p_c -= p_t: real rotations
    U1, U2 (2 x 2) and r with SUM = R(U2) diag(e^r, e^-r, e^-r, e^r) R(U1)."""
    M = np.array([[1.0, 0.0], [1.0, 1.0]])
    W, sv, Vt = np.linalg.svd(M)
    # x block: M = W diag(sv) Vt; p block is M^-T = W diag(1/sv) Vt (orthogonal W, V)
    r = np.log(sv[0])
    return Vt.astype(complex), W.astype(complex), r


SUM_X0 = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, -1], [0, 0, 0, 1]], dtype=float)


# ----------------------------------------------------------------------------
# passive (measurement-based) SUM gates and the factory built from them
# ----------------------------------------------------------------------------
#
# Each inline squeezer of the Bloch-Messiah SUM is replaced by a
# measurement-induced squeezer (Filip, Marek, Andersen, PRA 71, 042308
# (2005)): a 2 x 2 coupler of transmissivity T mixes the data mode with a
# squeezed-vacuum ancilla; one output is measured by homodyne detection and
# the outcome, times a gain, displaces the other output. With the ideal
# coupler [[sqrt T, sqrt(1-T)], [-sqrt(1-T), sqrt T]], an ancilla squeezed in
# x, the p quadrature measured and fed forward with gain -sqrt((1-T)/T):
#     x -> sqrt(T) x + sqrt(1-T) x_anc,   p -> p / sqrt(T),
# a squeezer of factor sqrt(T) with added x noise (1-T) e^(-2 r_anc). The SUM
# needs factor 1/phi (T = 1/phi^2 = 0.382) on the target's x and on the
# control's p (the latter with x and p swapped). The chip is then four
# passive 2 x 2 blocks per SUM gate (U1, two couplers C, U2), two
# squeezed-vacuum sources and two homodyne detectors.

SUM_T = float(np.exp(-2 * sum_gate_ideal()[2]))  # 1 / phi^2


def ideal_coupler(T=SUM_T):
    """The 2 x 2 coupler of a measurement-induced squeezer (outputs: kept,
    measured; inputs: data, ancilla)."""
    a, b = np.sqrt(T), np.sqrt(1 - T)
    return np.array([[a, b], [-b, a]], dtype=complex)


def measured_squeezer_channel(t, C, quad, ancilla_db, eta_det=1.0, phase_error=0.0, gains="calibrated"):
    """Gaussian channel ``(X, Y)`` (2 x 2 each, (x, p) of one mode, vacuum
    covariance = identity) of a measurement-induced squeezer built on the
    coupler ``C`` (2 x 2 complex, outputs (kept, measured) x inputs (data,
    ancilla); lossy allowed).

    ``quad='x'`` squeezes x (ancilla squeezed in x, p measured and fed onto
    the kept p); ``quad='p'`` squeezes p (the roles of x and p swapped).
    ``ancilla_db``: the ancilla's squeezing; ``eta_det``: homodyne efficiency
    (a loss before the detector); ``phase_error``: error of the homodyne
    angle (rad). ``gains='calibrated'`` sets the feed-forward gain so that the
    ancilla's anti-squeezed quadrature cancels in the realised device;
    ``'ideal'`` fixes it at the design value (ideal coupler, perfect
    detector). Exact for Gaussian inputs; GKP states see the same channel."""
    C = t.lift(C)
    XC = t.realify(C)  # (x_k, x_m, p_k, p_m) <- (x_d, x_a, p_d, p_a)
    YC = np.eye(4) - XC @ XC.T
    r = np.log(10.0) * float(ancilla_db) / 20.0
    if quad == "x":
        Va = np.diag([np.exp(-2 * r), np.exp(2 * r)])
        theta0, anti, fed = np.pi / 2, 3, 2  # measure p_m; ancilla anti-squeezed in p; feed the kept p
    elif quad == "p":
        Va = np.diag([np.exp(2 * r), np.exp(-2 * r)])
        theta0, anti, fed = 0.0, 1, 0
    else:
        raise ValueError("quad must be 'x' or 'p'")
    th = theta0 + t.lift(phase_error) if not np.isscalar(phase_error) else theta0 + float(phase_error)
    se = float(np.sqrt(eta_det))
    if np.isscalar(th):
        hsel = t.var(np.array([[0.0, se * np.cos(th), 0.0, se * np.sin(th)]]))
    else:
        z = t.var(np.zeros((1, 1)))
        hsel = t.blocks([[z, th.cos() * se, z, th.sin() * se]])
    Pk = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0]])
    K = Pk @ XC  # kept rows (2 x 4)
    hrow = hsel @ XC  # measured quadrature (1 x 4)
    if gains == "calibrated":
        # cancels the anti-squeezed ancilla quadrature in both kept quadratures
        h = hrow.gather([0], [anti])
        if abs(h.item()) <= 1e-9 * max(1.0, float(np.max(np.abs(K.value[:, anti])))):
            raise ValueError(
                "measured_squeezer_channel: the homodyne sees none of the ancilla's anti-squeezed quadrature "
                "(the ancilla and homodyne angles are 90 degrees apart), so the calibrated gain is infinite; "
                "trim the coupler's port phases (phases='calibrate') or use gains='ideal'")
        G = K.gather([0, 1], [anti]) * (-1.0 / h)
    elif gains == "ideal":
        g = -np.sqrt((1 - SUM_T) / SUM_T)
        G0 = np.zeros((2, 1))
        G0[0 if fed == 0 else 1, 0] = g
        G = t.var(G0)
    else:
        raise ValueError("gains must be 'calibrated' or 'ideal'")
    N = Pk + G @ hsel  # outputs after feed-forward, in terms of the coupler's outputs (2 x 4)
    M = N @ XC
    X = M.gather([0, 1], [0, 2])
    A = M.gather([0, 1], [1, 3])
    Y = A @ Va @ A.T + N @ YC @ N.T + (1.0 - eta_det) * (G @ G.T)
    return X, Y


def passive_sum_channel(t, U1, C0, C1, U2, ancilla_db, eta_det=1.0, phase_error=0.0, gains="calibrated"):
    """Realised SUM gate ``(X, Y)`` (4 x 4, xxpp on (control, target)) from
    four passive 2 x 2 blocks: ``U1``, the couplers ``C0`` (the control's
    p-squeezer) and ``C1`` (the target's x-squeezer), ``U2``; ideal blocks
    and infinite ancilla squeezing give ``SUM_X0`` exactly. See
    :func:`measured_squeezer_channel` for the other arguments."""
    X1, X2 = t.realify(U1), t.realify(U2)
    eye = np.eye(4)
    Y1 = eye - X1 @ X1.T
    Y2 = eye - X2 @ X2.T
    Xa, Ya = measured_squeezer_channel(t, C0, "p", ancilla_db, eta_det, phase_error, gains)
    Xb, Yb = measured_squeezer_channel(t, C1, "x", ancilla_db, eta_det, phase_error, gains)
    # embed the single-mode channels: control = mode 0 (rows/cols 0, 2), target = mode 1 (1, 3)
    E0 = np.array([[1.0, 0], [0, 0], [0, 1.0], [0, 0]])
    E1 = np.array([[0, 0], [1.0, 0], [0, 0], [0, 1.0]])
    S = E0 @ Xa @ E0.T + E1 @ Xb @ E1.T
    Ys = E0 @ Ya @ E0.T + E1 @ Yb @ E1.T
    X = X2 @ (S @ X1)
    Y = X2 @ (S @ Y1 @ S.T + Ys) @ X2.T + Y2
    return X, Y


IDEAL_BLOCKS = {"U1": sum_gate_ideal()[0], "C": ideal_coupler(), "U2": sum_gate_ideal()[1]}


def align_phases(S, S0, iters=50):
    """Port phases that bring the 2 x 2 block ``S`` closest to ``S0``:
    ``(phi_out, phi_in)`` (radians, two each) with ``diag(e^(i phi_out)) S
    diag(e^(i phi_in))`` nearest to ``S0`` in the Frobenius norm (alternating
    closed-form updates). Every port phase of the factory's blocks can be
    absorbed (static path lengths on the data rails; the ancilla's squeezing
    angle and the homodyne angle on the coupler's ancilla and measured
    ports), so these are the trims a layout realises. What remains is the
    splitting ratio, the loss and the invariant phase arg(S00 S11 / (S01 S10))."""
    S = np.asarray(S, dtype=complex)
    S0 = np.asarray(S0, dtype=complex)
    po, pi = np.zeros(2), np.zeros(2)
    for _ in range(iters):
        Sin = S * np.exp(1j * pi)[None, :]
        po = np.angle(np.sum(S0 * np.conj(Sin), axis=1))
        Sout = S * np.exp(1j * po)[:, None]
        pi = np.angle(np.sum(S0 * np.conj(Sout), axis=0))
    return po, pi


def _trim(spec, key):
    """The trims ``(phi_out, phi_in)`` (radians) of port group ``key`` ("U1",
    "C0", "C1", "U2"; "C" stands for both couplers) in a trims dict: values
    ``(phi_out, phi_in)`` in radians, or ``{"out_deg", "in_deg"}`` as the
    report gives them."""
    v = spec.get(key, spec.get("C")) if key in ("C0", "C1") else spec.get(key)
    if v is None:
        raise ValueError(f"no trims for {key!r} (keys: {sorted(spec)})")
    if isinstance(v, dict):
        return np.radians(np.asarray(v["out_deg"], float)), np.radians(np.asarray(v["in_deg"], float))
    po, pi = v
    return np.asarray(po, float), np.asarray(pi, float)


def _aligned(t, name, key, S, phases):
    """The block as used by the factory: ``S`` with its port phases trimmed
    (``phases='calibrate'``), given trims (a dict, see :func:`_trim`), or as
    is (``'none'``). ``name``: the ideal block; ``key``: its trims' key."""
    if isinstance(phases, str):
        if phases == "none":
            return t.lift(S), None
        if phases != "calibrate":
            raise ValueError("phases must be 'calibrate', 'none', a dict of trims or a list of them (one per CNOT)")
        val = S.value if hasattr(S, "value") else np.asarray(S, dtype=complex)
        po, pi = align_phases(val, IDEAL_BLOCKS[name])
    else:
        po, pi = _trim(phases, key)
    Sv = t.lift(S)
    return np.diag(np.exp(1j * po)) @ Sv @ np.diag(np.exp(1j * pi)), {"out_deg": np.degrees(po).tolist(), "in_deg": np.degrees(pi).tolist()}


def factory_passive(t, blocks, gkp_db, p_t, ancilla_db, eta_det=1.0, phase_error=0.0, gains="calibrated",
                    phases="calibrate", report=None):
    """(acceptance, output error) of the 15-to-1 factory whose CNOTs are
    passive measurement-based SUM gates, on the tape (differentiable with
    respect to the blocks).

    ``blocks``: dict with the 2 x 2 matrices (Vars or arrays) ``"U1"``,
    ``"C"`` (or ``"C0"`` and ``"C1"``) and ``"U2"``, shared by every SUM gate;
    or a list of such dicts, one per CNOT of the circuit (see
    :func:`distill_counts`). ``gkp_db``: GKP squeezing of the qubits;
    ``p_t``: input magic-state error; ``ancilla_db``: squeezing of the
    squeezers' ancillas. Chain: L1 (this module) -> L2 ``model_noise`` -> L3
    ``pair_pauli_rates`` -> L4 ``distill``.

    Each block is the 2 x 2 transmission block (outputs x inputs) of the
    device; reflected power counts as loss (multiple reflections between
    blocks are not modelled). U2 is U1 with its outputs exchanged (up to
    port phases): one design serves both, its outputs relabelled.

    ``phases='calibrate'`` (default) trims every port phase of every block to
    its ideal matrix (:func:`align_phases`): the data ports by static path
    lengths, the coupler's ancilla and measured ports by the ancilla's
    squeezing angle and the homodyne angle. The trims, in degrees per block
    and port, are appended to ``report`` (a list, one dict per gate or one for
    shared blocks) for the layout to realise; the gradient is taken at fixed
    trims, as for a calibrated chip. ``phases='none'`` uses the blocks as
    given; a dict ``{"U1": (phi_out, phi_in), "C": ..., "U2": ...}``
    (radians; ``"C0"`` and ``"C1"`` set the couplers apart) gives the trims of
    every gate, and a list of such dicts, one per CNOT, each gate's own. The
    report's entries are accepted as trims as they are, so trims calibrated at
    one wavelength can be held fixed at others: ``phases=report`` (per gate)
    or ``phases=report[0]`` (shared blocks)."""
    return t.distill(factory_passive_rates(t, blocks, gkp_db, p_t, ancilla_db, eta_det, phase_error, gains, phases, report))


def factory_passive_rates(t, blocks, gkp_db, p_t, ancilla_db, eta_det=1.0, phase_error=0.0, gains="calibrated",
                          phases="calibrate", report=None):
    """The flat rate vector (magic states, preparations, measurements, then
    the X and the Z rates of every CNOT) that :func:`factory_passive` feeds
    to ``distill``; same arguments."""
    nt, npr, nm, nc = distill_counts()
    per_gate = blocks if isinstance(blocks, (list, tuple)) else None
    if per_gate is not None and len(per_gate) != nc:
        raise ValueError(f"the circuit has {nc} CNOTs; got {len(per_gate)} block sets")
    gate_trims = phases if isinstance(phases, (list, tuple)) else None
    if gate_trims is not None and len(gate_trims) != nc:
        raise ValueError(f"the circuit has {nc} CNOTs; got {len(gate_trims)} trim sets")
    delta = 10 ** (-float(gkp_db) / 20)
    eye = np.eye(4)

    def rates_of(b, ph):
        u1, r1 = _aligned(t, "U1", "U1", b["U1"], ph)
        c0, rc0 = _aligned(t, "C", "C0", b.get("C0", b.get("C")), ph)
        c1, rc1 = _aligned(t, "C", "C1", b.get("C1", b.get("C")), ph)
        u2, r2 = _aligned(t, "U2", "U2", b["U2"], ph)
        if report is not None and r1 is not None:
            report.append({"U1": r1, "C0": rc0, "C1": rc1, "U2": r2})
        X, Y = passive_sum_channel(t, u1, c0, c1, u2, ancilla_db, eta_det, phase_error, gains)
        sig = t.model_noise(eye, X, Y, SUM_X0, delta**2 * eye, delta**-2 * eye)
        return t.pair_pauli_rates(sig.gather([0, 1], [0, 1])), t.pair_pauli_rates(sig.gather([2, 3], [2, 3]))

    if per_gate is None and gate_trims is None:
        x3, z3 = rates_of(blocks, phases)
        xs, zs = [x3] * nc, [z3] * nc
    else:
        xz = [rates_of(per_gate[i] if per_gate is not None else blocks, gate_trims[i] if gate_trims is not None else phases)
              for i in range(nc)]
        xs, zs = [a for a, _ in xz], [b for _, b in xz]
    pf = t.flip_probability(delta**2)
    pt = t.var(np.full((nt, 1), float(p_t)))
    return t.blocks([[pt]] + [[pf]] * (npr + nm) + [[x] for x in xs] + [[z] for z in zs])


def first_order_weights(gkp_db, p_t, protocol="15-to-1"):
    """``(e0, w)``: the output error ``e0`` of the factory with noiseless
    CNOTs (magic-state errors and the preparation and measurement flips of
    GKP qubits at ``gkp_db``) and the weights ``w`` (flat, the length of the
    rate vector, zero outside the CNOT entries) of its first-order
    expansion in the CNOT fault rates ``r``: ``e0 + w . r``. ``w`` is
    ``d output_error / d r`` at ``r = 0``: about 1 for a fault the checks
    miss, 0 for one they catch; the few slightly negative weights (above
    -1e-4: a caught fault that also rejects a bad magic state) are set to 0,
    so the expansion stays positive."""
    from .tape import Tape

    nt, npr, nm, nc = distill_counts(protocol)
    t = Tape()
    pf = t.flip_probability(10 ** (-float(gkp_db) / 10)).item().real
    nfix = nt + npr + nm
    r0 = np.concatenate([np.full(nt, float(p_t)), np.full(npr + nm, pf), np.zeros(6 * nc)]).reshape(-1, 1)
    rv = t.var(r0)
    _, e0 = t.distill(rv, protocol)
    w = t.grad(e0, [rv])[0].real.ravel()
    w[:nfix] = 0.0
    return e0.item().real, np.maximum(w, 0.0)


def factory_passive_objective(gkp_db, p_t, ancilla_db, eta_det=1.0, phase_error=0.0, gains="calibrated", fom="log_error",
                              phases="calibrate"):
    """Objective for designing the passive factory's blocks: a callable
    ``f(blocks) -> (value, grads)`` with ``blocks = {"U1": S, "C": S, "U2": S}``
    (each ``S[outputs, inputs]`` or ``S[outputs, inputs, frequencies]``),
    ``value`` to MAXIMISE (lightsim's convention) and ``grads[name] = dL/dRe S
    + i dL/dIm S`` of the same shape.

    ``fom="log_error"``: ``-log10(output error)`` (default); ``"error"``:
    ``-output error``; ``"first_order"``: ``-log10`` of the output error to
    first order in the CNOT faults (:func:`first_order_weights`), a surrogate
    for starting far from a working factory: the true output error saturates
    there (acceptance ~1e-80, zero gradient) while the first-order sum is
    linear in the gates' fault rates and never saturates. It equals the true
    error where the factory distils; switch to ``"log_error"`` once the true
    error (in ``f.last``) is below ``p_t``. Several frequencies are averaged (the blocks at
    frequency k form the factory evaluated at k). ``blocks`` may also be a
    list of such dicts, one per CNOT (block matrices times the loss and phase
    of the routing that leads to them). ``phases``: see
    :func:`factory_passive` (a list of trims per CNOT included). The last
    evaluation's acceptance, output error and port-phase trims per frequency
    are in ``f.last``: ``f.last[k]["phase_trims"]`` holds one entry per CNOT
    for per-gate blocks or trims (one for shared blocks), and can be passed
    back as ``phases`` to hold the trims of frequency ``k`` fixed."""
    from .tape import Tape

    def f(blocks):
        per_gate = isinstance(blocks, (list, tuple))
        gate_list = list(blocks) if per_gate else [blocks]
        arrs = [{k: np.asarray(v, dtype=complex) for k, v in b.items()} for b in gate_list]
        nk = max((a.shape[2] if a.ndim == 3 else 1) for b in arrs for a in b.values())
        grads = [{k: np.zeros_like(a) for k, a in b.items()} for b in arrs]
        total = 0.0
        f.last = []
        for k in range(nk):
            t = Tape()
            vs = [{n: t.var(a[:, :, k] if a.ndim == 3 else a) for n, a in b.items()} for b in arrs]
            rep = []
            rates = factory_passive_rates(t, vs if per_gate else vs[0], gkp_db, p_t, ancilla_db, eta_det, phase_error, gains,
                                          phases=phases, report=rep)
            acc, err = t.distill(rates)
            e = err.item().real
            first = None
            if fom == "first_order":
                e0, w = first_order_weights(gkp_db, p_t)
                first = e0 + t.lift(w.reshape(1, -1)) @ rates
                val = -1.0 * first.log() * (1.0 / np.log(10.0))
            elif fom == "log_error":
                val = -1.0 * err.log() * (1.0 / np.log(10.0))
            elif fom == "error":
                val = -1.0 * err
            else:
                raise ValueError("fom must be 'log_error', 'error' or 'first_order'")
            keys = [(i, n) for i, b in enumerate(vs) for n in b]
            gs = t.grad(val, [vs[i][n] for i, n in keys])
            for (i, n), g in zip(keys, gs):
                if arrs[i][n].ndim == 3:
                    grads[i][n][:, :, k] += g / nk
                else:
                    grads[i][n] += g / nk
            total += val.item().real / nk
            f.last.append({"acceptance": acc.item().real, "output_error": e, "phase_trims": rep,
                           "first_order_error": None if first is None else first.item().real})
        return total, (grads if per_gate else grads[0])

    f.last = []
    return f
