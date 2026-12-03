"""Three worked connections between lightsim (classical 3-D FDTD of the
devices) and lightsim.quantum (the quantum statistics of light in them).

The device data in ``data/`` are lightsim results from the worked examples
of su3labs.com/lightsim (lightsim-examples, master c17208c, 2026-11-22):

* ``q2``: a 220 nm silicon directional coupler and waveguide crossing
  (S-parameters, 1500-1600 nm) and the numbers the example derived;
* ``q1``: a silicon nitride microring (harmonic-inversion resonances) and
  directional coupler, with the example's Gaussian-boson-sampling statistics;
* ``q3``: mode overlaps of a 21-waveguide array (3-D FDTD, one run per input).

Each function recomputes the example's quantum figures with lightsim.quantum
and returns them next to the numbers the example's own script computed, plus
what lightsim.quantum adds (finite photon bandwidth, distinguishability,
detector models, source physics). Run ``python connections.py`` for a summary;
``python/tests/test_lightsim_connections.py`` asserts the agreement.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import lightsim.quantum as lq

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
C0 = lq.C0


def cload(x):
    return np.asarray(x["re"]) + 1j * np.asarray(x["im"])


# ---------------------------------------------------------------------------
# 1. Hong-Ou-Mandel visibility and fusion with a simulated coupler and crossing
# ---------------------------------------------------------------------------
def q2_fusion():
    cp = json.loads((DATA / "q2" / "coupler.json").read_text())
    cx = json.loads((DATA / "q2" / "crossing.json").read_text())
    ref = json.loads((DATA / "q2" / "derived.json").read_text())
    wl = np.asarray(cp["wavelengths_um"])
    bar, cross = cload(cp["bar"]), cload(cp["cross"])
    thru, xt = cload(cx["through"]), cload(cx["xtalk_n"])
    i0 = int(np.argmin(abs(wl - 1.55)))

    def coupler_matrix(b, c):
        return np.array([[b, c], [c, b]])

    # (a) HOM visibility per wavelength through the simulated coupler, monochromatic
    # photons, with the example's idealisation (|bar|, i|cross|: the 90-degree
    # phase that the coupler's mirror symmetry fixes). The raw simulated phases
    # make the symmetric 2x2 matrix non-passive (largest singular value
    # |b| + |c| > 1 when the phase is off 90 degrees), which lightsim.quantum
    # refuses: that offset is the discretisation artefact the example notes.
    v_ideal = []
    for b, c in zip(bar, cross):
        circ = lq.Circuit(2).matrix([0, 1], coupler_matrix(abs(b), 1j * abs(c)))
        h = lq.hom(circ, {"mode": 0, "shape": "gaussian", "sigma": 1e9}, {"mode": 1, "shape": "gaussian", "sigma": 1e9}, {"span": 1e10, "points": 3})
        v_ideal.append(h["visibility"])
    v_ideal = np.array(v_ideal)
    sv_raw = np.array([np.linalg.svd(coupler_matrix(b, c), compute_uv=False)[0] for b, c in zip(bar, cross)])
    phase_dev = np.degrees(np.angle(cross / bar)) - 90
    R, T = abs(cross) ** 2, abs(bar) ** 2
    v_formula = 2 * R * T / (R**2 + T**2)

    # (b) finite photon bandwidth: the coupler's S-matrix as a frequency table,
    # two identical Gaussian photons centred at 1550 nm
    sp = {"wavelengths": wl * 1e-6, "o3@0,o1@0": cross, "o4@0,o1@0": bar, "o3@0,o2@0": bar, "o4@0,o2@0": cross}
    for a, b in [("o3", "o1"), ("o4", "o1"), ("o3", "o2"), ("o4", "o2")]:
        sp[f"{b}@0,{a}@0"] = sp[f"{a}@0,{b}@0"]
    # idealised phases on the table as well (the raw phase offset is a discretisation artefact)
    sp_ideal = dict(sp)
    for k in list(sp_ideal):
        if isinstance(k, str) and "," in k:
            v = np.asarray(sp_ideal[k])
            sp_ideal[k] = abs(v) * (1j if ("o3@0,o1@0" in k or "o1@0,o3@0" in k or "o4@0,o2@0" in k or "o2@0,o4@0" in k) else 1)
    table = lq.table_from_sparams(sp_ideal, inputs=["o1", "o2"], outputs=["o4", "o3"])
    circ = lq.Circuit(2).add([0, 1], table)
    bandwidth = {}
    for fwhm_nm in (0.8, 8.0, 40.0):
        dnu = C0 / 1.55e-6**2 * fwhm_nm * 1e-9  # intensity FWHM in Hz
        sigma = dnu / (2 * np.sqrt(2 * np.log(2)))
        h = lq.hom(circ, {"mode": 0, "shape": "gaussian", "sigma": sigma}, {"mode": 1, "shape": "gaussian", "sigma": sigma}, {"span": 10 * sigma, "points": 241})
        bandwidth[f"{fwhm_nm} nm"] = h["visibility"]

    # (c) type-II fusion: crossing then two couplers (the example's composition)
    def circuit_matrix(b, c, t, x):
        x = x * np.exp(-1j * np.angle(t))
        t = abs(t)
        swap = np.array([[1, 0, 0, 0], [0, x, t, 0], [0, t, x, 0], [0, 0, 0, 1]], dtype=complex)
        dc = np.array([[b, c], [c, b]])
        z = np.zeros((2, 2))
        return np.block([[dc, z], [z, dc]]) @ swap

    wlx = np.asarray(cx["wavelengths_um"])
    ps, pe, ps_det = [], [], []
    for k, lam in enumerate(wl):
        t = np.interp(lam, wlx, thru.real) + 1j * np.interp(lam, wlx, thru.imag)
        x = np.interp(lam, wlx, xt.real) + 1j * np.interp(lam, wlx, xt.imag)
        m = circuit_matrix(abs(bar[k]), 1j * abs(cross[k]), t, x)
        s, e = _bsm(m)
        ps.append(s)
        pe.append(e)
        # with threshold detectors of 90 % efficiency
        ps_det.append(_bsm(m, eta=0.9, threshold=True)[0])
    ps, pe = np.array(ps), np.array(pe)
    return {
        "wavelengths_um": wl.tolist(),
        "hom_1550": float(v_ideal[i0]), "hom_1550_example": ref["hom_1550"],
        "hom_min": float(v_ideal.min()), "hom_min_example": ref["hom_min"],
        "hom_formula_max_dev": float(np.max(abs(v_ideal - v_formula))),
        "raw_phase_offset_deg_1550": float(phase_dev[i0]),
        "raw_largest_singular_value_1550": float(sv_raw[i0]),
        "hom_vs_bandwidth": bandwidth,
        "fusion_1550": float(ps[i0]), "fusion_1550_example": ref["fusion_1550"],
        "fusion_error_1550": float(pe[i0]), "fusion_error_1550_example": ref["fusion_error_1550"],
        "fusion_min": float(ps.min()), "fusion_min_example": ref["fusion_min"],
        "fusion_1550_threshold_eta09": float(ps_det[i0]),
    }


def _bsm(m, eta=1.0, threshold=False):
    """Bell-state measurement success and error of a 4x4 circuit (patterns
    attributed with the ideal circuit), via lightsim.quantum's Fock engine."""
    det = {"efficiency": eta, "resolution": {"type": "threshold"} if threshold else {"type": "pnr"}}
    h = 1 / np.sqrt(2)
    bells = {
        "phi+": [([1, 0, 1, 0], h), ([0, 1, 0, 1], h)],
        "phi-": [([1, 0, 1, 0], h), ([0, 1, 0, 1], -h)],
        "psi+": [([1, 0, 0, 1], h), ([0, 1, 1, 0], h)],
        "psi-": [([1, 0, 0, 1], h), ([0, 1, 1, 0], -h)],
    }
    ideal = np.kron(np.eye(2), np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)) @ np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    pairs = [(0, 2), (0, 3), (1, 2), (1, 3), (0, 1), (2, 3)]

    def outcome_probs(mat, terms, detector):
        out = {}
        for a, b in pairs:
            pat = [0, 0, 0, 0]
            pat[a] = pat[b] = 1
            mask = [{"modes": [k], "mask": {"detect": {"n": pat[k], "detector": detector}}} for k in range(4)]
            r = lq.run({"circuit": {"kind": "matrix", "matrix": lq.cmatrix(mat)}, "tasks": [{"type": "fock", "input": [{"occupation": o, "amplitude": c} for o, c in terms], "measure": mask}]})
            out[(a, b)] = r["results"][0]["probability_of_success"]
        return out

    owner = {}
    for name, terms in bells.items():
        for k, p in outcome_probs(ideal, terms, None).items():
            if p > 1e-9:
                owner.setdefault(k, []).append(name)
    owner = {k: v[0] for k, v in owner.items() if len(v) == 1}
    good = bad = 0.0
    for name, terms in bells.items():
        for k, p in outcome_probs(m, terms, det).items():
            if k in owner:
                if owner[k] == name:
                    good += p / 4
                else:
                    bad += p / 4
    return good, bad / (good + bad) if good + bad > 0 else 0.0


# ---------------------------------------------------------------------------
# 2. Gaussian boson sampling from simulated ring and coupler data
# ---------------------------------------------------------------------------
def q1_gbs():
    g = json.loads((DATA / "q1" / "gbs.json").read_text())
    mode = json.loads((DATA / "q1" / "mode.json").read_text())
    r, eta = g["r"], g["eta"]
    us, ui = cload(g["U_signal"]), cload(g["U_idler"])
    n = us.shape[0]
    circ = lq.Circuit(2 * n).matrix(range(n), us).matrix(range(n, 2 * n), ui)

    def stats(rr):
        state = [{"op": "two_mode_squeeze", "mode": k, "mode2": n + k, "r": rr} for k in range(n)]
        state += [{"op": "loss", "mode": k, "transmission": eta} for k in range(2 * n)]
        state += [{"op": "circuit"}]
        res = lq.run({"circuit": circ, "tasks": [{"type": "gaussian", "state": state, "threshold": "all"}]})["results"][0]
        return np.array(res["mean_photons"]), np.array(res["click_numbers"]), {"".join(map(str, c["clicks"])): c["probability"] for c in res["threshold"]}

    nbar, clicks, patterns = stats(r)
    ex = g["sim"]
    tv = 0.5 * sum(abs(patterns[k] - ex["patterns"][k]) for k in ex["patterns"])

    # the ring as a squeezer from its simulated resonances
    pump, sig, idl = g["pump"], g["signal"], g["idler"]
    rs = {
        "f_pump": pump["freq_hz"], "q_pump": pump["Q"], "q_signal": sig["Q"], "q_idler": idl["Q"],
        "escape_pump": pump["escape"], "escape_signal": sig["escape"], "escape_idler": idl["escape"],
        "fsr": g["fsr_ghz"] * 1e9, "length": g["ring_length_um"] * 1e-6, "gamma": g["gamma_per_w_m"],
    }
    fp, fs, fi = (rs["fsr"] * rs[k] / f for k, f in (("q_pump", pump["freq_hz"]), ("q_signal", sig["freq_hz"]), ("q_idler", idl["freq_hz"])))
    p_th = np.pi**2 / (2 * rs["gamma"] * rs["length"] * rs["escape_pump"] * fp * np.sqrt(fs * fi))
    eps = g["pump_power_w"] / p_th  # chi(3): parametric gain grows with pump power
    eta_sq = np.sqrt(rs["escape_signal"] * rs["escape_idler"])
    sq_db = -10 * np.log10(1 - eta_sq * 4 * eps / (1 + eps) ** 2)
    r_eps = np.log((1 + eps) / (1 - eps))
    nbar_eps, clicks_eps, _ = stats(r_eps)

    # pulsed operation: JSA, purity and heralded statistics of the same ring
    ring = {
        "f_pump": pump["freq_hz"], "f_signal": sig["freq_hz"], "f_idler": idl["freq_hz"],
        "q_pump": pump["Q"], "q_signal": sig["Q"], "q_idler": idl["Q"],
        "escape_pump": pump["escape"], "escape_signal": sig["escape"], "escape_idler": idl["escape"],
        "length": rs["length"], "ng": g["ng_ring"], "gamma": rs["gamma"],
    }
    kappa = np.pi * pump["freq_hz"] / pump["Q"]
    src = lq.run({"tasks": [{"type": "ring_source", "ring": ring, "pulse": {"energy": 1e-12, "duration": 0.1 / kappa}, "points": 121, "span_linewidths": 20}]})["results"][0]
    return {
        "nbar": nbar.tolist(), "nbar_example": ex["nbar"], "nbar_max_dev": float(np.max(abs(nbar - np.array(ex["nbar"])))),
        "clicks": clicks.tolist(), "clicks_example": ex["clicks"], "clicks_max_dev": float(np.max(abs(clicks - np.array(ex["clicks"])))),
        "tv_patterns_vs_example": float(tv),
        "p_th_w": float(p_th), "p_th_w_example": g["p_th_w"],
        "eps_power_ratio": float(eps), "x_example": g["x"],
        "squeezing_db_eps": float(sq_db), "squeezing_db_example": g["squeezing_db"],
        "r_from_eps": float(r_eps), "r_example": r,
        "nbar_from_eps": nbar_eps.tolist(), "clicks_from_eps": clicks_eps.tolist(),
        "pulsed_source": {k: src[k] for k in ("mean_pairs", "purity", "schmidt_number")} | {"heralded": src["heralded"]},
        "mode_ng": mode["ng"],
    }


# ---------------------------------------------------------------------------
# 3. Two-photon quantum walk in a simulated waveguide array
# ---------------------------------------------------------------------------
def q3_walk():
    z = np.load(DATA / "q3" / "overlaps_3d.npz")
    ref = json.loads((DATA / "q3" / "derived.json").read_text())
    modes = json.loads((DATA / "q3" / "modes.json").read_text())
    b_in, b_out, gram = z["B_in"].copy(), z["B_out"].copy(), z["G"]
    n = b_in.shape[0]
    for q in range(n):  # mirror symmetry fills the columns not simulated
        if np.isnan(b_in[0, q]) and not np.isnan(b_in[0, n - 1 - q]):
            b_in[:, q], b_out[:, q] = b_in[::-1, n - 1 - q], b_out[::-1, n - 1 - q]
    w, v = np.linalg.eigh(0.5 * (gram + gram.conj().T))
    s = (v / np.sqrt(w)) @ v.conj().T
    u = (s @ b_out) @ np.linalg.inv(s @ b_in)  # Lowdin-orthogonalised transfer matrix
    q1, q2 = n // 2, n // 2 + 1

    # two indistinguishable photons: lightsim.quantum distribution -> correlation matrix.
    # The overlap-derived matrix is slightly non-passive (largest singular value
    # ~1.03, numerical error of the FDTD overlaps), so the two-photon outcomes are
    # computed without a dilation (every photon detected)
    sv_max = float(np.linalg.svd(u, compute_uv=False)[0])
    inp = [0] * n
    inp[q1] = inp[q2] = 1
    occ, probs = lq.fock_distribution(u, inp, no_loss=True)
    gam = np.zeros((n, n))
    for o, p in zip(occ, probs):
        idx = [i for i, k in enumerate(o) for _ in range(k)]
        if len(idx) != 2:
            continue  # a photon was lost
        a, b = idx
        if a == b:
            gam[a, a] = 2 * p
        else:
            gam[a, b] = gam[b, a] = p
    a_, b_ = u[:, q1], u[:, q2]
    gam_formula = np.abs(np.outer(a_, b_) + np.outer(b_, a_)) ** 2
    c3 = modes["design"]["c3d_per_um"]
    length = float(z["length_um"])
    h = np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)
    ew, ev = np.linalg.eigh(h)
    u_th = (ev * np.exp(1j * c3 * length * ew)) @ ev.T
    gam_th = np.abs(np.outer(u_th[:, q1], u_th[:, q2]) + np.outer(u_th[:, q2], u_th[:, q1])) ** 2

    def similarity(g1, g2):
        return float(np.sum(np.sqrt(g1 * g2)) ** 2 / (np.sum(g1) * np.sum(g2)))

    # partially distinguishable photons (spectral overlap |<a|b>|^2 = 0.8)
    overlap = 0.8
    gr = [[1, np.sqrt(overlap)], [np.sqrt(overlap), 1]]
    lam, vec = np.linalg.eigh(np.array(gr))
    amps = [[complex(np.conj(vec[k, i]) * np.sqrt(max(lam[i], 0))) for i in range(2)] for k in range(2)]
    photons = [{"mode": q1, "shape": "amplitudes", "amplitudes": [[c.real, c.imag] for c in amps[0]]}, {"mode": q2, "shape": "amplitudes", "amplitudes": [[c.real, c.imag] for c in amps[1]]}]
    # the spectral engine dilates lossy circuits, so it gets U / sigma_max (passive);
    # the correlation similarity does not depend on the overall scale
    res = lq.run({"circuit": {"kind": "matrix", "matrix": lq.cmatrix(u / sv_max)}, "frequency": 1.934e14, "tasks": [{"type": "spectral", "photons": photons, "grid": {"span": 1.0, "points": 2}}]})["results"][0]
    gam_pd = np.zeros((n, n))
    for o in res["outcomes"]:
        idx = [i for i, k in enumerate(o["occupation"]) for _ in range(k)]
        if len(idx) != 2:
            continue
        a, b = idx
        if a == b:
            gam_pd[a, a] = 2 * o["probability"]
        else:
            gam_pd[a, b] = gam_pd[b, a] = o["probability"]
    return {
        "unitarity_dev": float(np.max(abs(u.conj().T @ u - np.eye(n)))),
        "largest_singular_value": sv_max,
        "gamma_max_dev_formula": float(np.max(abs(gam - gam_formula))),
        "similarity": similarity(gam, gam_th), "similarity_example": ref["similarity"],
        "similarity_overlap_0.8": similarity(gam_pd, gam_th),
        "bunching_fraction": float(np.trace(gam) / 2 / np.sum(np.triu(gam))),
        "bunching_fraction_overlap_0.8": float(np.trace(gam_pd) / 2 / np.sum(np.triu(gam_pd))),
    }


if __name__ == "__main__":
    for name, f in (("q2: HOM and fusion", q2_fusion), ("q1: Gaussian boson sampling", q1_gbs), ("q3: quantum walk", q3_walk)):
        out = f()
        print(f"== {name}")
        for k, v in out.items():
            if isinstance(v, list) and len(v) > 6:
                continue
            print(f"  {k}: {v}")
