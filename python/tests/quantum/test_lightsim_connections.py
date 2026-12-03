"""The three worked connections to lightsim reproduce the numbers the
lightsim-examples scripts computed from the same device data."""

import sys
from pathlib import Path

import pytest

# The worked connections and their device data are in examples/quantum/lightsim
# of the repository: three folders up from here in a checkout, two when the
# tests and the examples folder are copied side by side (the wheel tests).
_here = Path(__file__).resolve()
_found = [d for d in (_here.parents[k] / "examples" / "quantum" / "lightsim" for k in (3, 2)) if (d / "connections.py").is_file()]
if not _found:
    pytest.skip("examples/quantum/lightsim (the worked connections and their data) is not next to the tests", allow_module_level=True)
sys.path.insert(0, str(_found[0]))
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
