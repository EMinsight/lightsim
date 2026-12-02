"""Travelling-wave lithium tantalate modulator against its paper.

C. Wang, D. Fang, J. Zhang, A. Kotz, G. Lihachev, M. Churaev, Z. Li,
A. Schwarzenberger, X. Ou, C. Koos, T. J. Kippenberg, "Ultrabroadband
thin-film lithium tantalate modulator for high-speed communications",
arXiv:2407.16324 (open access): x-cut LiTaO3, 600 nm film etched halfway
(300 nm slab), waveguide width 1.2 um, 2.4 um from each sidewall to the
electrode (6 um gap), 19 um signal electrode, 800 nm silver electrodes
(resistivity 1.55e-6 ohm cm), 1.4 um SiO2 cladding, 4.7 um buried oxide,
525 um high-resistivity silicon, 6 mm push-pull phase shifters, 50 ohm
source and load. Measured: V_pi L 2.8 V cm (V_pi 4.8 V), microwave index
2.22 at 50 GHz (optical group index 2.25, simulated), RF loss
0.58 dB cm^-1 GHz^-1/2 (silver; 0.77 for gold electrodes), S11 below
-18 dB, electro-optic 3-dB bandwidth about 110 GHz.

Material: r33 = 30.5 pm/V as that group states (C. Wang et al., Nature 629,
784 (2024)), r13 = 6.84 pm/V (Casson et al. 2004), r22 = r51 = 0 (not
given); static permittivity 41.1 (Jacob et al. 2004) and 43 (Wang et al.
2024); loss tangent 6.5e-4 at 11.4 GHz (Jacob et al. 2004); indices from
Bond (1965). Not given, assumed and varied: sidewall angle (70 deg), the
1.2 um width taken at the rib base, ground width (100 um), silicon
conductivity (0.1 S/m, 1 kohm cm). The 525 um handle is cut at 150 um with
an insulating bottom, as in published_devices.py. 2-D finite elements on
the CPU.

    PYTHONPATH=python python3 benchmarks/electro_optic/lt_modulator.py [--quick]
"""

from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path

import lightsim.electro_optic as eo

HERE = Path(__file__).resolve().parent
QUICK = "--quick" in sys.argv
PAPER = {"VpiL_Vcm": 2.8, "Vpi_V": 4.8, "n_rf_50GHz": 2.22, "n_g_optical_simulated": 2.25, "rf_loss_db_per_cm_sqrtGHz_silver": 0.58,
         "rf_loss_db_per_cm_sqrtGHz_gold": 0.77, "s11_db_max": -18.0, "bandwidth_3db_GHz": 110.0, "length_mm": 6.0}


def pockels_lt(r33=30.5e-12, r13=6.84e-12):
    """Voigt rows (6 x 3) of class 3m with r22 = r51 = 0."""
    return [[0.0, 0.0, r13], [0.0, 0.0, r13], [0.0, 0.0, r33], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]


def spec(sidewall=70.0, ground=100e-6, sigma_si=0.1, metal_sigma=1.0 / 1.55e-8, width_at_base=True):
    film, slab, w, gap = 600e-9, 300e-9, 1.2e-6, 6e-6
    wt = w - 2 * (film - slab) / math.tan(math.radians(sidewall)) if width_at_base else w
    dev = dict(
        crystal="LiTaO3", cut="x-cut", film=film, slab=slab, width_top=wt, sidewall=sidewall, box_thickness=4.7e-6, substrate=150e-6,
        cladding=1.4e-6, gap=gap, signal_width=19e-6, ground_width=ground, metal_thickness=0.8e-6, metal="Au", air=150e-6, two_arms=True,
        rib_size=30e-9, metal_size=100e-9, max_size=10e-6, pockels=pockels_lt(), metal_conductivity=metal_sigma, crystal_tan_delta=6.5e-4,
        substrate_conductivity=sigma_si,
    )
    c = 0.5 * 19e-6 + 0.5 * gap
    win = lambda x: [x - 2.2e-6, -1.2e-6, x + 2.2e-6, 1.8e-6]  # noqa: E731
    return {
        "wavelength": 1.55e-6,
        "device": {"tfln": dev},
        "rf": {"route": "fem-2d", "drive": {"signal": 1.0, "ground1": 0.0, "ground2": 0.0}},
        "waveguides": [
            {"name": "arm1", "window": win(-c), "polarization": "te", "mesh_size": 0.1e-6, "refine": [[["rib1"], 25e-9]]},
            {"name": "arm2", "window": win(c), "polarization": "te", "mesh_size": 0.1e-6, "refine": [[["rib2"], 25e-9]]},
        ],
        "checks": {"diagonal_only": True},
        "line": {"signal": "signal", "grounds": ["ground1", "ground2"], "wheeler_delta": 20e-9, "frequencies": [1e9, 10e9, 25e9, 50e9, 100e9]},
        "modulator": {"arms": ["arm1", "arm2"], "length": 6e-3, "z_source": 50.0, "z_load": 50.0, "f_max": 400e9,
                      "frequencies": [10e9, 25e9, 50e9, 67e9, 100e9, 110e9, 150e9, 200e9]},
    }


def row(label, sp):
    t0 = time.time()
    r = eo.run(sp)
    ln, tw, m = r["line"], r["modulator"]["travelling_wave"], r["modulator"]
    f = ln["frequencies"]
    i50 = f.index(50e9)
    return {
        "variant": label,
        "VpiL_Vcm": m["VpiL_Vcm"], "Vpi_6mm": m["Vpi"],
        "n_m": ln["n_m"], "Z0": ln["Z0"], "optical_group_index": tw["group_index"],
        "loss_db_per_cm_sqrtGHz_at_50GHz": ln["loss_db_per_cm"][i50] / math.sqrt(50.0),
        "loss_db_per_cm": dict(zip([f"{v / 1e9:.0f} GHz" for v in f], ln["loss_db_per_cm"])),
        "bandwidth_3db_GHz": tw["bandwidth_3db"] / 1e9,
        "response_db": dict(zip([f"{v / 1e9:.0f} GHz" for v in tw["frequencies"]], tw["response_db"])),
        "neff_arm1": r["waveguides"]["arm1"]["neff"],
        "seconds": time.time() - t0,
    }


def main():
    rows = [row("as stated (assumptions: sidewall 70 deg, width at the base, grounds 100 um, Si 0.1 S/m)", spec())]
    if not QUICK:
        rows += [
            row("sidewall 60 deg", spec(sidewall=60.0)),
            row("sidewall 80 deg", spec(sidewall=80.0)),
            row("1.2 um is the top width", spec(width_at_base=False)),
            row("grounds 50 um", spec(ground=50e-6)),
            row("grounds 150 um", spec(ground=150e-6)),
            row("lossless silicon", spec(sigma_si=0.0)),
            row("silicon 1 S/m", spec(sigma_si=1.0)),
            row("gold electrodes (2.2e-6 ohm cm, as the paper's comparison)", spec(metal_sigma=1.0 / 2.2e-8)),
        ]
        sp = spec()
        sp["device"]["tfln"].pop("pockels")
        rows.append(row("library r33 = 27.1 pm/V (Casson 2004, unclamped)", sp))
    out = {"paper": PAPER, "level": "2-D finite elements (CPU): first-order Pockels perturbation, quasi-TEM line, small-signal travelling-wave model", "rows": rows}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "lt_modulator.json").write_text(json.dumps(out, indent=1))
    for r in rows:
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ("loss_db_per_cm",)}))


if __name__ == "__main__":
    main()
