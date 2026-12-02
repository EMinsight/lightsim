"""Fabrication Monte Carlo (lightsim.variability): geometry, statistics, samplers, runs.

The validation cases of the guide (docs/guide/variability.md) are here:
offsets against closed forms, roughness statistics, effective-index and
ring-resonance spreads against first-order sensitivities, samplers and
seeds, and (with LIGHTSIM_DEVICE set) GPU against CPU on the same samples.
"""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

import lightsim.layout as ll
import lightsim.variability as lv
from lightsim.layout import booleans as lb

DEVICE = os.environ.get("LIGHTSIM_DEVICE", "cpu")
um = 1e-6


def rect(x0, y0, x1, y1):
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], dtype=float)


def strip_tech(sidewall=0.0):
    return ll.Technology(
        [
            ll.Level("box", -2.0, 2.0, "sio2"),
            ll.Level("clad", 0.0, 2.0, "sio2"),
            ll.Level("core", 0.0, 0.22, "si", [(1, 0)], sidewall_angle=sidewall, mesh_order=1),
        ],
        {"si": ll.Material("si", 3.476), "sio2": ll.Material("sio2", 1.444)},
    )


# --- (1) offset geometry against closed forms --------------------------------


def test_width_bias_is_exact_at_corners_and_holes():
    """A rectangle, and a regular 64-gon ring (a hole), under over- and under-etch."""
    lay = ll.Layout("c", {(1, 0): [rect(0, -0.25 * um, 10 * um, 0.25 * um)]})
    fab = lv.Fabrication(strip_tech(), [lv.Variation("width", "core", 0.01)])
    for dw in (-0.04, -0.01, 0.0, 0.02, 0.06):  # um, the full width change
        (core,) = [l for l in fab.geometry(lv.Sample(0, {"width:core": dw}), lay) if l.name == "core"]
        d = dw / 2 * um
        assert lb.area(core.polygons) == pytest.approx((10 * um + 2 * d) * (0.5 * um + 2 * d), rel=1e-9)
    # a ring of 64 sides: apothems a_o, a_i; the miter offset keeps it regular
    N, ao, ai = 64, 5 * um, 4.5 * um
    t = (np.arange(N) + 0.5) * 2 * np.pi / N
    ro, ri = ao / math.cos(math.pi / N), ai / math.cos(math.pi / N)
    ring = [np.c_[ro * np.cos(t), ro * np.sin(t)], np.c_[ri * np.cos(t), ri * np.sin(t)][::-1]]
    lay = ll.Layout("ring", {(1, 0): [ring]})
    k = N * math.tan(math.pi / N)
    assert lb.area(lay.polygons[(1, 0)]) == pytest.approx(k * (ao**2 - ai**2), rel=1e-9)
    for dw in (-0.05, 0.05):
        d = dw / 2 * um
        (core,) = [l for l in fab.geometry(lv.Sample(0, {"width:core": dw}), lay) if l.name == "core"]
        assert lb.area(core.polygons) == pytest.approx(k * ((ao + d) ** 2 - (ai - d) ** 2), rel=1e-9)
    # rounded growth of a rectangle: the Minkowski sum with a disc (arcs within 2e-4)
    fab_r = lv.Fabrication(strip_tech(), [lv.Variation("width", "core", 0.01)], bias_join="round")
    lay = ll.Layout("c", {(1, 0): [rect(0, 0, 2 * um, 1 * um)]})
    (core,) = [l for l in fab_r.geometry(lv.Sample(0, {"width:core": 0.2}), lay) if l.name == "core"]
    d = 0.1 * um
    assert lb.area(core.polygons) - (2 * um * 1 * um + 2 * d * 3 * um) == pytest.approx(math.pi * d * d, rel=2e-4)


def test_global_variations_apply():
    tech = strip_tech()
    tech.levels.append(ll.Level("heater", 1.5, 0.2, "sio2", [(2, 0)]))
    fab = lv.Fabrication(
        tech,
        [lv.Variation("thickness", "core", 0.005), lv.Variation("index", "si", 0.01), lv.Variation("overlay_x", "heater", 0.05), lv.Variation("overlay_y", "heater", 0.05), lv.Variation("sidewall_angle", "core", 1.0)],
    )
    s = lv.Sample(0, {"thickness:core": 0.004, "index:si": 0.02, "overlay_x:heater": 0.03, "overlay_y:heater": -0.01, "sidewall_angle:core": 2.0})
    t = fab.technology_of(s)
    assert t.level("core").thickness == pytest.approx(0.224) and t.level("core").sidewall_angle == 2.0
    assert t.materials["si"].n(1.55e-6) == pytest.approx(3.496)
    lay = ll.Layout("c", {(1, 0): [rect(0, -0.25 * um, 10 * um, 0.25 * um)], (2, 0): [rect(0, -1 * um, 2 * um, 1 * um)]})
    h = [l for l in fab.geometry(s, lay) if l.name == "heater"][0]
    c = np.asarray(h.polygons[0]).mean(axis=0)
    assert c == pytest.approx([1.03 * um, -0.01 * um], abs=1e-12)
    with pytest.raises(ValueError):
        lv.Fabrication(tech, [lv.Variation("width", "nope", 0.01)])


def test_tolerances_give_variations():
    t = ll.Tolerances(width={"core": 0.02}, overlay={"heater": 0.05}, source="test")
    vs = lv.from_tolerances(t)
    assert [v.name for v in vs] == ["width:core", "overlay_x:heater", "overlay_y:heater"] and vs[0].sigma == 0.02
    with pytest.warns(UserWarning):
        assert lv.from_tolerances(None) == []


# --- (2) roughness statistics -------------------------------------------------


def _acf(x, maxlag):
    x = x - x.mean()
    f = np.fft.rfft(x, 2 * len(x))
    r = np.fft.irfft(f * np.conj(f))[: maxlag + 1] / np.arange(len(x), len(x) - maxlag - 1, -1)
    return r


@pytest.mark.parametrize("kind", ["exponential", "gaussian"])
def test_roughness_statistics(kind):
    sigma, Lc, h = 3e-9, 50e-9, 5e-9
    L = 200 * um
    ler = lv.LineEdgeRoughness(sigma, Lc, kind, spacing=h)
    rms, lc = [], []
    for seed in range(12):
        region = ler.apply(lb.union([rect(0, 0, L, 2 * um)]), np.random.default_rng(seed))
        r = np.asarray(region[0][0])
        top = r[(r[:, 1] > 1 * um) & (r[:, 0] > 1 * um) & (r[:, 0] < L - 1 * um)]
        top = top[np.argsort(top[:, 0])]
        y = top[:, 1] - 2 * um
        assert np.allclose(np.diff(top[:, 0]), h, rtol=1e-3)
        rms.append(y.std())
        a = _acf(y, int(4 * Lc / h))
        lags = np.arange(len(a)) * h
        target = 1 / math.e
        k = int(np.argmax(a / a[0] < target))
        # interpolate where the ACF crosses 1/e: the correlation length of both forms
        lc.append(np.interp(target, [a[k] / a[0], a[k - 1] / a[0]], [lags[k], lags[k - 1]]))
    assert np.mean(rms) == pytest.approx(sigma, rel=0.03)
    assert np.mean(lc) == pytest.approx(Lc, rel=0.06)


def test_correlated_sidewalls_keep_the_width():
    """With the correlated field, the two walls of a narrow waveguide move together."""
    sigma, Lc = 5e-9, 1 * um
    region = lb.union([rect(0, -0.25 * um, 100 * um, 0.25 * um)])
    out = lv.LineEdgeRoughness(sigma, Lc, "gaussian", sidewalls="correlated", spacing=20e-9).apply(region, np.random.default_rng(3))
    r = np.asarray(out[0][0])
    xs = np.linspace(5 * um, 95 * um, 400)
    top = r[r[:, 1] > 0]
    bot = r[r[:, 1] < 0]
    yt = np.interp(xs, *top[np.argsort(top[:, 0])].T)
    yb = np.interp(xs, *bot[np.argsort(bot[:, 0])].T)
    width = yt - yb
    centre = 0.5 * (yt + yb)
    # walls 0.5 um apart in a field of correlation exp(-r^2 / Lc^2): rho = exp(-0.25)
    rho = math.exp(-0.25)
    assert width.std() == pytest.approx(sigma * math.sqrt(2 * (1 - rho)), rel=0.3)
    assert centre.std() == pytest.approx(sigma * math.sqrt((1 + rho) / 2), rel=0.3)
    ind = lv.LineEdgeRoughness(sigma, Lc, "gaussian", spacing=20e-9).apply(region, np.random.default_rng(3))
    r = np.asarray(ind[0][0])
    top, bot = r[r[:, 1] > 0], r[r[:, 1] < 0]
    w2 = np.interp(xs, *top[np.argsort(top[:, 0])].T) - np.interp(xs, *bot[np.argsort(bot[:, 0])].T)
    assert w2.std() == pytest.approx(math.sqrt(2) * sigma, rel=0.3)  # independent walls


def test_particles_missing_and_merged_elements():
    rng = np.random.default_rng(0)
    # an array of 400 pillars (0.2 um squares, pitch 0.5 um)
    pillars = [rect(i * 0.5 * um, j * 0.5 * um, i * 0.5 * um + 0.2 * um, j * 0.5 * um + 0.2 * um) for i in range(20) for j in range(20)]
    region = lb.union(pillars)
    assert len(region) == 400
    miss = lv.MissingElements(0.1).apply(region, rng)
    assert 400 - len(miss) == pytest.approx(40, abs=20)
    merged = lv.MergedElements(0.05).apply(region, np.random.default_rng(1))
    assert len(merged) < 400
    voids = lv.Particles(density=2.0 / um**2, radius=20e-9, kind="void")
    bb = ((0, 0), (10 * um, 10 * um))
    d = voids.discs(bb, np.random.default_rng(2))
    assert len(d) == pytest.approx(200, abs=45)
    slab = lb.union([rect(0, 0, 10 * um, 10 * um)])
    holes = voids.apply(slab, np.random.default_rng(2), bb)
    assert lb.area(holes) < 100 * um**2
    lay = ll.Layout("c", {(1, 0): [rect(0, -0.25 * um, 10 * um, 0.25 * um)]})
    fab = lv.Fabrication(strip_tech(), defects=[lv.Particles(density=0.5 / um**2, radius=50e-9, kind="particle", material="sio2", z=(0.22, 0.3))])
    lv_ = fab.geometry(lv.Sample(0, {}, seed=5), lay)
    assert any(l.name.startswith("particle#") for l in lv_)


# --- (6) samplers and seeds ---------------------------------------------------


def test_samplers():
    vs = [lv.Variation("width", "core", 0.01), lv.Variation("thickness", "core", 0.005, distribution="uniform")]
    for method in ("mc", "lhs", "sobol"):
        a = lv.sample(vs, 64, method, seed=7)
        b = lv.sample(vs, 64, method, seed=7)
        assert [s.values for s in a] == [s.values for s in b] and [s.seed for s in a] == [s.seed for s in b]
        assert [s.values for s in lv.sample(vs, 64, method, seed=8)] != [s.values for s in a]
        x = np.array([s.values["width:core"] for s in a])
        assert abs(x.mean()) < 0.01 * (0.6 if method == "mc" else 0.1) and x.std() == pytest.approx(0.01, rel=0.25 if method == "mc" else 0.05)
    # a Latin hypercube puts one point in each of the n strata of each variable
    U = lv.unit_points("lhs", 50, 3, seed=1)
    for j in range(3):
        assert sorted(np.floor(U[:, j] * 50).astype(int)) == list(range(50))
    # Sobol points cover the cube more evenly than independent ones
    from scipy.stats import qmc

    assert qmc.discrepancy(lv.unit_points("sobol", 256, 4, 1)) < 0.2 * qmc.discrepancy(lv.unit_points("mc", 256, 4, 1))
    # sample i does not depend on how many are drawn (mc, sobol): runs extend
    for method in ("mc", "sobol"):
        assert [s.values for s in lv.sample(vs, 8, method, 3)] == [s.values for s in lv.sample(vs, 16, method, 3)[:8]]
        assert [s.values for s in lv.sample(vs, 8, method, 3, start=8)] == [s.values for s in lv.sample(vs, 16, method, 3)[8:]]
    c = lv.corners(vs, 3, "axial")
    assert len(c) == 5 and c[0].values == {"width:core": 0.0, "thickness:core": 0.0} and c[2].values["width:core"] == pytest.approx(0.03)
    assert len(lv.corners(vs, 2, "all")) == 5


def test_same_seed_same_geometry(tmp_path):
    lay = ll.Layout("c", {(1, 0): [rect(0, -0.25 * um, 5 * um, 0.25 * um)]})
    fab = lv.Fabrication(strip_tech(), [lv.Variation("width", "core", 0.01)], [lv.LineEdgeRoughness(2e-9, 40e-9)])
    s = lv.sample(fab.variations, 2, "sobol", seed=11)
    a = fab.export(s[0], lay, tmp_path / "a.gds")
    fab.export(lv.sample(fab.variations, 2, "sobol", seed=11)[0], lay, tmp_path / "b.gds")
    fab.export(s[1], lay, tmp_path / "c.gds")
    assert a == {"core": (1, 0)}
    assert (tmp_path / "a.gds").read_bytes()[-200:] == (tmp_path / "b.gds").read_bytes()[-200:]
    pa, pc = ll.read_gds(tmp_path / "a.gds").polygons[(1, 0)], ll.read_gds(tmp_path / "c.gds").polygons[(1, 0)]
    assert len(pa[0]) > 100 and not (len(pa[0]) == len(pc[0]) and np.allclose(pa[0], pc[0]))


# --- statistics, sensitivities, stopping, checkpoints ------------------------


def test_statistics_sensitivities_and_resume(tmp_path):
    vs = [lv.Variation("width", "core", 1.0), lv.Variation("thickness", "core", 1.0)]
    mc = lv.MonteCarlo(vs, "sobol", seed=2)
    f = lv.per_sample(lambda s: {"y": 3 * s.values["width:core"] + 1 * s.values["thickness:core"], "z": 1.0})
    res = mc.run(f, n=512, spec=lambda m: m["y"] < 3.0)
    st = res.summary("y")
    assert st["mean"] == pytest.approx(0, abs=0.02) and st["std"] == pytest.approx(math.sqrt(10), rel=0.02)
    assert res.yield_ == pytest.approx(0.8286, abs=0.02)  # P(N(0, 10) < 3)
    lo, hi = res.yield_interval()
    assert lo < 0.8286 < hi
    sens = res.sensitivities("y")
    assert sens["width:core"][0] == pytest.approx(3.0, rel=1e-6) and sens["r2"] == pytest.approx(1.0)
    sob = res.sensitivities("y", "sobol")
    assert sob["width:core"] == pytest.approx(0.9, abs=0.05) and sob["thickness:core"] == pytest.approx(0.1, abs=0.05)
    # stopping rule: a mean known to 5 % of sigma after ~400 samples of 1024
    res2 = mc.run(f, n=1024, batch=32, stop=lv.StoppingRule("y", abs_stderr=0.05 * math.sqrt(10), min_samples=64))
    assert 300 < len(res2.samples) < 600
    # checkpoints: an interrupted run resumes without evaluating the samples again
    cp = tmp_path / "mc.jsonl"
    calls = []

    def g(batch):
        calls.extend(s.index for s in batch)
        return [{"y": s.values["width:core"]} for s in batch]

    mc.run(g, samples=mc.samples(20), checkpoint=cp)
    r = mc.run(g, samples=mc.samples(40), checkpoint=cp)
    assert calls == list(range(40)) and len(r.samples) == 40
    with pytest.raises(ValueError):
        lv.MonteCarlo(vs, "mc", seed=2).run(g, n=4, checkpoint=cp)


# --- (3), (4) effective-index and ring-resonance spreads ---------------------


def _neff(w_um, t_um, lam=1.55e-6, group=False):
    from lightsim.xsection import CrossSection

    xs = CrossSection.strip(core_width=w_um * um, core_thickness=t_um * um, step=10e-9, side_margin=1.2e-6)
    m = xs.solve(lam, num_modes=1, group_index=group)[0]
    return (m.neff.real, float(m.n_group)) if group else m.neff.real


def test_neff_and_ring_resonance_spread_against_first_order():
    """Monte Carlo over width and thickness, through the fabricated geometry,
    against sigma_n = sqrt((dn/dw sw)^2 + (dn/dt st)^2) and the resonance
    shift d(lambda) = lambda dn / n_g of a ring (bend neglected)."""
    w0, t0, sw, st = 0.5, 0.22, 0.010, 0.005
    lam0 = 1.55e-6
    n0, ng = _neff(w0, t0, group=True)
    dndw = (_neff(w0 + 0.01, t0) - _neff(w0 - 0.01, t0)) / 0.02
    dndt = (_neff(w0, t0 + 0.005) - _neff(w0, t0 - 0.005)) / 0.01
    sigma_n = math.hypot(dndw * sw, dndt * st)
    # the samples' widths come from the fabricated layout (the offset), the thicknesses from the technology
    L = 10.0
    lay = ll.Layout("wg", {(1, 0): [rect(0, -w0 / 2 * um, L * um, w0 / 2 * um)]})
    fab = lv.Fabrication(strip_tech(), [lv.Variation("width", "core", sw), lv.Variation("thickness", "core", st)])
    radius = 10 * um
    Lr = 2 * math.pi * radius
    m_order = round(Lr * n0 / lam0)
    lam_nom = Lr * n0 / m_order

    def evaluate(s):
        core = [l for l in fab.geometry(s, lay) if l.name == "core"][0]
        w = float(np.ptp(np.asarray(core.polygons[0])[:, 1])) / um
        t = (core.zmax - core.zmin) / um
        n = _neff(w, t)
        # resonance of order m: m lambda = n_eff(lambda) Lr, with n_eff(lambda) linear about lam0 (slope from n_g)
        dn_dlam = (n0 - ng) / lam0
        lam_r = Lr * (n - dn_dlam * lam0) / (m_order - Lr * dn_dlam)
        return {"neff": n, "width": w, "lam": lam_r}

    res = lv.MonteCarlo(fab, "sobol", seed=4).run(lv.per_sample(evaluate), n=64)
    widths = res.values("width")
    assert np.std(widths) == pytest.approx(sw, rel=0.05)
    assert res.summary("neff")["std"] == pytest.approx(sigma_n, rel=0.08)
    sigma_lam = lam_nom / ng * sigma_n
    assert res.summary("lam")["std"] == pytest.approx(sigma_lam, rel=0.08)
    sens = res.sensitivities("neff")
    assert sens["width:core"][0] == pytest.approx(dndw, rel=0.05) and sens["thickness:core"][0] == pytest.approx(dndt, rel=0.05)


# --- an S-parameter Monte Carlo through run_many ------------------------------


def _wire_mc(device, n=4):
    lay = ll.Layout("wire", {(1, 0): [rect(0, -0.25 * um, 4 * um, 0.25 * um)]})
    ports = [{"name": "o1", "x": 0.0, "y": 0.0, "width": 0.5, "orientation": 180.0, "layer": [1, 0]}, {"name": "o2", "x": 4.0, "y": 0.0, "width": 0.5, "orientation": 0.0, "layer": [1, 0]}]
    fab = lv.Fabrication(strip_tech(), [lv.Variation("width", "core", 0.02)], [lv.LineEdgeRoughness(3e-9, 50e-9)])

    def metric(sp):
        return {"t": float(abs(sp["o2", "o1"][0]) ** 2), "phase": float(np.angle(sp["o2", "o1"][0]))}

    ev = lv.SParameterEvaluator(fab, lay, ports, metric, device=device, is_3d=False, effective_index=True, resolution=25, wavelengths=np.array([1.55e-6]), margin=1.0)
    return lv.MonteCarlo(fab, "sobol", seed=9).run(ev, n=n, batch=n), ev


def test_sparameter_monte_carlo_cpu():
    res, ev = _wire_mc("cpu")
    t = res.values("t")
    assert len(t) == 4 and np.all((t > 0.8) & (t < 1.02))
    ph = res.values("phase")
    assert np.std(np.unwrap(ph)) > 0  # the widths differ, so do the phases
    assert ev.timing["run"] > 0


@pytest.mark.skipif(DEVICE == "cpu", reason="set LIGHTSIM_DEVICE to a GPU")
def test_gpu_matches_cpu_on_the_same_samples():
    cpu, _ = _wire_mc("cpu")
    gpu, _ = _wire_mc(DEVICE)
    assert [s.values for s in cpu.samples] == [s.values for s in gpu.samples]
    np.testing.assert_allclose(gpu.values("t"), cpu.values("t"), rtol=2e-3)
    np.testing.assert_allclose(gpu.values("phase"), cpu.values("phase"), atol=2e-3)


# --- (5) sidewall-roughness scattering loss against Payne-Lacey (GPU) --------


@pytest.mark.skipif(DEVICE == "cpu", reason="set LIGHTSIM_DEVICE to a GPU")
def test_roughness_loss_against_payne_lacey():
    """2-D silicon slab guide, rough over 20 um: the loss scales as sigma^2 and
    sits within 25 % of the Payne-Lacey model (benchmarks/variability/payne_lacey.py
    runs the full sweep)."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "benchmarks" / "variability" / "payne_lacey.py"
    spec = importlib.util.spec_from_file_location("payne_lacey", path)
    pl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pl)
    T0 = pl.measure(0, 50, 1, 20.0, DEVICE)[0]
    alphas = []
    for s in (4.0, 8.0):
        T = pl.measure(s, 50.0, 12, 20.0, DEVICE, workers=2)[0]
        a = -math.log(T / T0) / 20.0
        alphas.append(a)
        assert a / pl.payne_lacey(s * 1e-3, 0.05) == pytest.approx(1.0, abs=0.25)
    assert math.log(alphas[1] / alphas[0]) / math.log(2) == pytest.approx(2.0, abs=0.3)
