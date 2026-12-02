"""Electro-optic pipeline against published devices.

Runs the native pipeline (``lightsim.electro_optic.run``, CPU) on three
published lithium niobate devices, with the materials and dimensions the
papers report; dimensions a paper does not give are listed as assumptions
and varied to show how much they matter:

1. micro-Mach-Zehnder of C. Wang, M. Zhang, B. Stern, M. Lipson, M. Loncar,
   Opt. Express 26, 1547 (2018): V_pi L (push-pull) and the lumped RC limit;
2. travelling-wave Mach-Zehnder of C. Wang et al., Nature 562, 101 (2018):
   quasi-TEM line (Z0, n_m, loss), V_pi and the small-signal 3-dB bandwidth
   for the 5, 10 and 20 mm devices;
3. z-cut microring of I. Krasnokutska, J.-L. J. Tambasco, A. Peruzzo,
   Sci. Rep. 9, 11086 (2019): resonance tuning in pm/V.

Usage: ``python benchmarks/electro_optic/published_devices.py [--quick]``
(writes ``results/published_devices.json``).
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import lightsim.electro_optic as eo

HERE = Path(__file__).resolve().parent
SPECS = HERE / "specs"
QUICK = "--quick" in sys.argv


def load(name):
    return json.loads((SPECS / name).read_text())


def wang_oe():
    base = load("wang2018_oe_mzm.json")
    rows = []
    variants = [("as in the spec", {})]
    if not QUICK:
        variants += [
            ("sidewall 60 deg", {"sidewall": 60}),
            ("sidewall 80 deg", {"sidewall": 80}),
            ("no cladding (air)", {"cladding": 0.0}),
            ("cladding 2 um", {"cladding": 2e-6}),
            ("electrodes 0.8 um thick", {"metal_thickness": 0.8e-6}),
        ]
    for label, change in variants:
        spec = copy.deepcopy(base)
        spec["device"]["tfln"].update(change)
        spec.pop("comment", None)
        t0 = time.time()
        r = eo.run(spec)
        a1, a2 = r["waveguides"]["arm1"], r["waveguides"]["arm2"]
        dd = a1["dneff_dV_diagonal_only"] - a2["dneff_dV_diagonal_only"]
        c_line = r["rf"]["capacitance_per_m"]
        c_dev = c_line * spec["modulator"]["length"]
        rows.append({
            "variant": label,
            "VpiL_Vcm": r["modulator"]["VpiL_Vcm"],
            "VpiL_diagonal_only_Vcm": 1.55e-6 / (2 * abs(dd)) * 100,
            "Vpi_2mm": r["modulator"]["Vpi"],
            "neff": a1["neff"],
            "metal_loss_db_per_cm": a1["loss_db_per_cm"],
            "C_pF_2mm": c_dev * 1e12,
            "f_RC_GHz": 1.0 / (2 * 3.141592653589793 * 50.0 * c_dev) * 1e-9,
            "resolve_symmetric_rel_diff": a1["resolve"]["symmetric_rel_diff"],
            "seconds": time.time() - t0,
        })
        print(f"  Wang OE 2018 [{label}]: VpiL {rows[-1]['VpiL_Vcm']:.3f} V cm (diagonal-only {rows[-1]['VpiL_diagonal_only_Vcm']:.3f}), C {rows[-1]['C_pF_2mm']:.3f} pF, f_RC {rows[-1]['f_RC_GHz']:.1f} GHz", flush=True)
    return {"paper": {"VpiL_Vcm": 1.8, "Vpi_2mm": 9.0, "C_pF": 0.2, "bandwidth_GHz": 15.0}, "rows": rows}


def wang_nature_spec(gap, signal_width):
    """Nature 562, 101 (2018): x-cut, 600 nm film, 300 nm slab, 800 nm top width,
    1.1 um Au, 800 nm PECVD SiO2 cladding, 4.7 um buried oxide, Si handle.
    Not given: sidewall angle (70 deg assumed), electrode gap and signal width
    (varied), ground width (50 um assumed); the 500 um handle is cut at 150 um
    with an insulating bottom."""
    c = 0.5 * signal_width + 0.5 * gap
    dev = dict(
        crystal="LiNbO3", cut="x-cut", film=600e-9, slab=300e-9, width_top=800e-9, sidewall=70.0,
        box_thickness=4.7e-6, substrate=150e-6, cladding=0.8e-6, gap=gap, signal_width=signal_width,
        ground_width=50e-6, metal_thickness=1.1e-6, metal="Au", air=150e-6, two_arms=True,
        rib_size=30e-9, metal_size=100e-9, max_size=10e-6,
    )
    win = lambda x: [x - 2.0e-6, -1.2e-6, x + 2.0e-6, 1.6e-6]  # noqa: E731
    return {
        "wavelength": 1.55e-6,
        "device": {"tfln": dev},
        "rf": {"route": "fem-2d", "drive": {"signal": 1.0, "ground1": 0.0, "ground2": 0.0}},
        "waveguides": [
            {"name": "arm1", "window": win(-c), "polarization": "te", "mesh_size": 0.1e-6, "refine": [[["rib1"], 25e-9]]},
            {"name": "arm2", "window": win(c), "polarization": "te", "mesh_size": 0.1e-6, "refine": [[["rib2"], 25e-9]]},
        ],
        "line": {"signal": "signal", "grounds": ["ground1", "ground2"], "wheeler_delta": 20e-9, "frequencies": [1e9, 10e9, 50e9, 100e9]},
        "modulator": {"arms": ["arm1", "arm2"], "length": 20e-3, "lengths": [5e-3, 10e-3, 20e-3], "z_source": 50.0, "z_load": 50.0, "f_max": 400e9},
    }


def _run_matched(spec):
    # two passes: the optical group index first, then the line with n_m = n_g
    s1 = copy.deepcopy(spec)
    s1["modulator"].pop("n_m")
    r1 = eo.run(s1)
    spec["modulator"]["n_m"] = r1["modulator"]["travelling_wave"]["group_index"]
    return eo.run(spec)


def wang_nature():
    rows = []
    combos = [(5e-6, 20e-6, None)] if QUICK else [(5e-6, 15e-6, None), (5e-6, 20e-6, None), (5e-6, 30e-6, None), (5.5e-6, 20e-6, None), (4.5e-6, 20e-6, None), (5e-6, 20e-6, "stated design: n_m = n_g, Z0 = 50 ohm")]
    for gap, ws, note in combos:
        t0 = time.time()
        spec = wang_nature_spec(gap, ws)
        if note:
            # the paper's stated design: microwave index matched to the optical group index, 50 ohm
            spec["modulator"]["z0"] = 50.0
            spec["modulator"]["n_m"] = "match"
        r = eo.run(spec) if not note else _run_matched(spec)
        ln, tw = r["line"], r["modulator"]["travelling_wave"]
        rows.append({
            "note": note or "",
            "gap_um": gap * 1e6, "signal_width_um": ws * 1e6,
            "Z0": ln["Z0"], "n_m": ln["n_m"], "n_g_optical": tw["group_index"],
            "loss_db_per_cm": dict(zip([f"{f / 1e9:g} GHz" for f in ln["frequencies"]], ln["loss_db_per_cm"])),
            "VpiL_Vcm": r["modulator"]["VpiL_Vcm"],
            "Vpi": dict(zip(["5 mm", "10 mm", "20 mm"], r["modulator"]["Vpi_per_length"])),
            "bandwidth_GHz": dict(zip(["5 mm", "10 mm", "20 mm"], [b * 1e-9 for b in tw["bandwidth_3db_per_length"]])),
            "metal_loss_db_per_cm": r["waveguides"]["arm1"]["loss_db_per_cm"],
            "seconds": time.time() - t0,
        })
        b = rows[-1]
        print(f"  Wang Nature 2018 [gap {b['gap_um']:.1f} um, signal {b['signal_width_um']:.0f} um]: Z0 {b['Z0']:.1f} ohm, n_m {b['n_m']:.3f}, n_g {b['n_g_optical']:.3f}, VpiL {b['VpiL_Vcm']:.2f} V cm, BW {b['bandwidth_GHz']}", flush=True)
    paper = {"VpiL_Vcm": {"5 mm": 2.2, "10 mm": 2.3, "20 mm": 2.8}, "Vpi": {"5 mm": 4.4, "10 mm": 2.3, "20 mm": 1.4}, "bandwidth_GHz": {"5 mm": 100, "10 mm": 80, "20 mm": "> 45"}, "Z0": "near 50", "n_m": "about 2.2 (group index, matched to the optics)"}
    return {"paper": paper, "rows": rows}


def ring():
    base = load("krasnokutska2019_ring.json")
    base.pop("comment", None)
    rows = []
    variants = [("electrode 10 um wide", None)]
    if not QUICK:
        variants += [("electrode 4 um wide", 2e-6), ("electrode 30 um wide", 15e-6)]
    for label, half in variants:
        spec = copy.deepcopy(base)
        if half is not None:
            for s in spec["section"]["shapes"]:
                if s["name"] == "signal":
                    s["rect"][0], s["rect"][2] = -half, half
        t0 = time.time()
        r = eo.run(spec)
        w = r["waveguides"]["ring"]
        rows.append({
            "variant": label, "shift_pm_per_V": r["ring"]["shift_pm_per_V"], "group_index": r["ring"]["group_index"],
            "neff": w["neff"], "dneff_dV": w["dneff_dV"], "dneff_dV_diagonal_only": w["dneff_dV_diagonal_only"],
            "shift_pm_per_V_diagonal_only": r["ring"]["shift_pm_per_V"] * w["dneff_dV_diagonal_only"] / w["dneff_dV"],
            "seconds": time.time() - t0,
        })
        print(f"  Krasnokutska 2019 [{label}]: {rows[-1]['shift_pm_per_V']:.2f} pm/V (diagonal-only {rows[-1]['shift_pm_per_V_diagonal_only']:.2f}), n_g {rows[-1]['group_index']:.3f}", flush=True)
    return {"paper": {"shift_pm_per_V": 3.0, "group_index_TM": 2.33}, "rows": rows}


def main():
    out = {}
    print("micro-MZI (Opt. Express 2018)", flush=True)
    out["wang2018_oe_mzm"] = wang_oe()
    print("microring (Sci. Rep. 2019)", flush=True)
    out["krasnokutska2019_ring"] = ring()
    print("travelling-wave MZM (Nature 2018)", flush=True)
    out["wang2018_nature_tw"] = wang_nature()
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / ("published_devices_quick.json" if QUICK else "published_devices.json")).write_text(json.dumps(out, indent=1))
    print("## done", flush=True)


if __name__ == "__main__":
    main()
