"""The three worked connections to lightsim reproduce the numbers the
lightsim-examples scripts computed from the same device data."""

import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "quantum" / "lightsim"))
import connections  # noqa: E402


def test_q2_hom_and_fusion():
    r = connections.q2_fusion()
    assert abs(r["hom_1550"] - r["hom_1550_example"]) < 1e-9
    assert abs(r["hom_min"] - r["hom_min_example"]) < 1e-9
    assert r["hom_formula_max_dev"] < 1e-9
    assert abs(r["fusion_1550"] - r["fusion_1550_example"]) < 1e-9
    assert abs(r["fusion_error_1550"] - r["fusion_error_1550_example"]) < 1e-9
    assert abs(r["fusion_min"] - r["fusion_min_example"]) < 1e-9


def test_q1_gbs():
    r = connections.q1_gbs()
    assert r["nbar_max_dev"] < 1e-9
    assert r["clicks_max_dev"] < 1e-9
    assert r["tv_patterns_vs_example"] < 1e-9
    assert abs(r["p_th_w"] / r["p_th_w_example"] - 1) < 1e-9


def test_q3_walk():
    r = connections.q3_walk()
    assert r["gamma_max_dev_formula"] < 1e-12
    assert abs(r["similarity"] - r["similarity_example"]) < 1e-9
