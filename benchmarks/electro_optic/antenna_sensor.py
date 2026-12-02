"""Antenna-coupled electro-optic field sensor, end to end.

A bowtie antenna on a thin-film lithium niobate chip drives two short
electrodes on either side of a rib waveguide; an incident plane wave
(100 GHz band) becomes a voltage across the 5 um gap, its field enters the
waveguide's permittivity through the full Pockels tensor, and the light
picks up a phase. Two routes give the phase per incident V/m:

* hierarchical: (1) the antenna alone on a coarse grid (cells >= 1 um),
  transmitting (input impedance Z_a) and receiving under a plane wave
  (open-circuit voltage V_oc = V - Z_a I); (2) the electrodes as a load,
  from 3-D grid statics on the GPU (capacitance C_e, field per volt along
  the waveguide) or from the 2-D quasi-TEM line (open stubs, for long
  electrodes); (3) V_gap = V_oc Z_L / (Z_a + Z_L); (4) the Pockels overlap of
  the field per volt with the optical mode, integrated along the waveguide;
* direct: one full-wave run resolving the antenna, the electrodes and the
  waveguide (cells down to 0.1 um), its field in the waveguide per incident
  V/m integrated along the waveguide, then the same Pockels overlap.

Waveguide stack of C. Wang et al., Nature 562, 101 (2018): x-cut LiNbO3,
600 nm film, 300 nm slab, 800 nm top width, 4.7 um buried oxide on a 500 um
silicon handle (sidewall 70 degrees assumed). The antenna, the electrodes
(5 um gap, 10 um wide, 0.5 um thick, perfect conductors at RF), the chip size
and the absence of a cladding are our design.

    PYTHONPATH=python python3 benchmarks/electro_optic/antenna_sensor.py report
    PYTHONPATH=python python3 benchmarks/electro_optic/antenna_sensor.py run --stage antenna --device cuda:0 --out DIR
    ... --stage direct --le 100e-6 ; --stage statics --le 100e-6 ; --stage combine
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

import lightsim as ls
import lightsim.electro_optic as eo
from lightsim import rf

UM, MM = 1e-6, 1e-3
LAM = 1.55e-6

# waveguide stack (Wang et al. 2018) and our sensor design
P = dict(
    film=0.6 * UM, slab=0.3 * UM, width_top=0.8 * UM, sidewall=70.0, box=4.7 * UM, si=0.5 * MM,
    gap=5 * UM, w_e=10 * UM, t_m=0.5 * UM, apex=20 * UM, arm=0.35 * MM, flare=30.0,
    chip_x=1.6 * MM, chip_z=1.6 * MM, margin_tf=0.25 * MM, margin_sf=0.2 * MM,
    f0=100e9, fwidth=25e9, f_lo=60e9, f_hi=140e9, n_freq=9,
)
FREQS = np.linspace(P["f_lo"], P["f_hi"], P["n_freq"])
RT: dict = {}  # run_time override (smoke tests)
MESHES: dict = {}  # frozen meshes by scene key (--meshes FILE)


def static_eps():
    """Static (clamped) permittivity of x-cut LiNbO3 in the simulation frame
    (x lateral, y vertical, z along the waveguide), from the library."""
    c = eo.crystal("LiNbO3", LAM)
    rot = np.asarray(eo.cut("x-cut"))
    e = rot @ np.diag(c["eps_static"]) @ rot.T
    return tuple(float(e[i, i]) for i in range(3))


def domain():
    p = P
    tf_lo = (-p["chip_x"] / 2 - p["margin_tf"], -p["box"] - p["si"] - p["margin_tf"], -p["chip_z"] / 2 - p["margin_tf"])
    tf_hi = (p["chip_x"] / 2 + p["margin_tf"], p["margin_tf"], p["chip_z"] / 2 + p["margin_tf"])
    lo = tuple(a - p["margin_sf"] for a in tf_lo)
    hi = tuple(a + p["margin_sf"] for a in tf_hi)
    return lo, hi, tf_lo, tf_hi


def chip(sim, rib: bool):
    """Silicon handle, buried oxide, the LiNbO3 slab over the chip and the rib along z."""
    p = P
    hx, hz = p["chip_x"] / 2, p["chip_z"] / 2
    sim.add_medium(ls.Medium("si_rf", eps=11.7))
    sim.add_medium(ls.Medium("ox_rf", eps=3.9))
    sim.add_medium(ls.Medium("ln_rf", eps=static_eps()))
    sim.add_structure(ls.Box((-hx, -p["box"] - p["si"], -hz), (hx, -p["box"], hz)), "si_rf")
    sim.add_structure(ls.Box((-hx, -p["box"], -hz), (hx, 0.0, hz)), "ox_rf")
    sim.add_structure(ls.Box((-hx, 0.0, -hz), (hx, p["slab"], hz)), "ln_rf")
    if rib:
        h = p["film"] - p["slab"]
        wb = p["width_top"] + 2 * h / math.tan(math.radians(p["sidewall"]))
        verts = [(-wb / 2, p["slab"]), (wb / 2, p["slab"]), (p["width_top"] / 2, p["film"]), (-p["width_top"] / 2, p["film"])]
        sim.add_structure(ls.PolySlab(verts, -hz, hz, axis="z"), "ln_rf")


def arm_polygon(sgn: int):
    """(x, z) vertices of one bowtie arm, apex on the outer edge of its electrode."""
    p = P
    xa = p["gap"] / 2 + p["w_e"]
    t = math.tan(math.radians(p["flare"]))
    a, L = p["apex"] / 2, p["arm"]
    v = [(xa, -a), (xa + L, -a - L * t), (xa + L, a + L * t), (xa, a)]
    v = [(sgn * x, z) for x, z in v]
    return v if sgn > 0 else [v[0], v[3], v[2], v[1]][::-1]


def base_tag(le):
    """File tag of an electrode length (and of a gap other than 5 um)."""
    return ("" if abs(P["gap"] - 5e-6) < 1e-12 else f"g{P['gap'] * 1e6:.2f}_") + f"le{le * 1e6:.0f}"


def scene_key(kind, le=None, rib_step=0.1 * UM):
    """Key of a scene in a frozen-mesh file."""
    if kind == "antenna":
        return "antenna"
    return "direct_" + base_tag(le) + ("" if rib_step == 0.1 * UM else f"_h{rib_step * 1e9:.0f}")


def signal():
    return ls.GaussianPulse(P["f0"], P["fwidth"])


def antenna_scene(receive: bool, run_time=400e-12, min_step=1 * UM):
    """The antenna alone on a coarse grid: arms as perfect sheets on the
    buried oxide, the LiNbO3 slab averaged into the first cell, a lumped port
    between the apices (excited for Z_a, a 50-ohm load under the plane wave
    for V_oc)."""
    p = P
    lo, hi, tf_lo, tf_hi = domain()
    xa = p["gap"] / 2 + p["w_e"]
    mesh = ls.GeometryMesh(frequency=p["f_hi"], min_step=min_step, lines=([-xa, xa], [0.0], [-p["apex"] / 2, 0.0, p["apex"] / 2]))
    mesh = MESHES.get(scene_key("antenna"), mesh)
    sim = ls.Simulation(min=lo, max=hi, mesh=mesh, run_time=run_time, shutoff=1e-6)
    chip(sim, rib=False)
    for sgn in (1, -1):
        v = arm_polygon(sgn)
        sim.add_metal_sheet(rf.MetalSheet("y", 0.0, polygon=v))
    port = rf.LumpedPort("feed", (-xa, 0.0, 0.0), (xa, 0.0, 0.0), "x", FREQS, excite=not receive, signal=None if receive else signal())
    sim.add_port(port)
    if receive:
        sim.add_source(ls.TFSF(tf_lo, tf_hi, 1, "-", "Ex", signal(), name="inc"))
    return sim


def direct_scene(le: float, run_time=400e-12, min_step=0.1 * UM, rib_step=0.1 * UM):
    """Everything resolved: arms and electrodes as 0.5 um perfect conductors
    on the slab, the rib in the gap, the plane wave from above."""
    p = P
    lo, hi, tf_lo, tf_hi = domain()
    g, top = p["gap"] / 2, p["slab"] + p["t_m"]
    xe = g + p["w_e"]
    # the rib and the gap at rib_step; 1 um along z around the electrode ends and the apices
    over = [((-g, -0.5 * UM, lo[2]), (g, top + 0.5 * UM, hi[2]), (rib_step, rib_step, 1.0))]
    for zc in (-le / 2, le / 2, -p["apex"] / 2, p["apex"] / 2):
        over.append(((-xe - 2 * UM, -1 * UM, zc - 8 * UM), (xe + 2 * UM, top + 1 * UM, zc + 8 * UM), (1.0, 1.0, 1 * UM)))
    lines = ([-xe, -g, g, xe], [0.0, p["slab"], top], sorted({-le / 2, le / 2, -p["apex"] / 2, p["apex"] / 2}))
    mesh = ls.GeometryMesh(frequency=p["f_hi"], min_step=min_step, overrides=over, lines=lines)
    mesh = MESHES.get(scene_key("direct", le, rib_step), mesh)
    sim = ls.Simulation(min=lo, max=hi, mesh=mesh, run_time=run_time, shutoff=1e-6)
    chip(sim, rib=True)
    sim.add_medium(rf.Metal("metal"))
    for sgn in (1, -1):
        x0, x1 = (g, g + p["w_e"]) if sgn > 0 else (-g - p["w_e"], -g)
        sim.add_structure(ls.Box((x0, p["slab"], -le / 2), (x1, top, le / 2)), "metal")
        sim.add_structure(ls.PolySlab(arm_polygon(sgn), p["slab"], top, axis="y"), "metal")
    sim.add_source(ls.TFSF(tf_lo, tf_hi, 1, "-", "Ex", signal(), name="inc"))
    zr = le / 2 + 15 * UM
    sim.add_monitor(ls.DFTMonitor("rib", (-g - 0.5 * UM, -1.0 * UM, -zr), (g + 0.5 * UM, top + 0.5 * UM, zr), FREQS))
    return sim


def report(sim, label):
    r = sim.mesh_report()
    dt, steps = sim.time_info()
    out = {"scene": label, "cells_per_axis": [a["cells"] for a in r.axes], "cells": r.cells, "cells_total": r.cells_total,
           "min_step": r.min_step, "min_step_axis": r.min_step_axis, "min_step_reason": r.min_step_reason, "dt": dt,
           "steps_run_time": steps, "steps_per_period_100GHz": 1.0 / (P["f0"] * dt), "memory_gb": r.memory_bytes / 1e9,
           "cell_updates_1e12": r.cells_total * steps / 1e12}
    print(json.dumps(out))
    return out


def run_info(sim, res, seconds, device):
    dt, steps = sim.time_info()
    st = res.stats
    return {"device": device, "seconds": seconds, "dt": dt, "steps_run": int(st["steps"]), "stopped_early": bool(st.get("stopped_early", False)),
            "steps_per_period_100GHz": 1.0 / (P["f0"] * dt), "cells_total": int(np.prod([len(a) - 1 for a in sim.grid()])),
            "gcells_per_s": np.prod([len(a) - 1 for a in sim.grid()]) * int(st["steps"]) / seconds / 1e9}


def stage_antenna(out, device):
    """Transmit (Z_a) and receive (V_oc per incident V/m) runs of the antenna alone."""
    res_all = {}
    sim = antenna_scene(False, **RT)
    t = time.time()
    res = sim.run(device=device)
    tx = rf.port(res, "feed")
    res_all["transmit"] = run_info(sim, res, time.time() - t, device)
    sim = antenna_scene(True, **RT)
    t = time.time()
    res = sim.run(device=device)
    rx = rf.port(res, "feed")
    res_all["receive"] = run_info(sim, res, time.time() - t, device)
    _, S = res.source_spectrum("inc", freqs=FREQS)
    za = tx["z"]
    voc = rf.open_circuit_voltage(res, "feed", za) / S
    cx = lambda a: {"re": np.real(a).tolist(), "im": np.imag(a).tolist()}  # noqa: E731
    res_all.update({"freqs": FREQS.tolist(), "z_a": cx(za), "v_oc_per_incident": cx(voc), "v_load_per_incident": cx(rx["v"] / S),
                    "i_load_per_incident": cx(rx["i"] / S), "s11_transmit": cx(tx["s11"])})
    json.dump(res_all, open(os.path.join(out, "antenna.json"), "w"), indent=1)
    print("antenna:", json.dumps({k: res_all[k] for k in ("transmit", "receive")}))
    print("Z_a (R - iX):", np.round(za, 1))
    print("|V_oc| per V/m (mm):", np.round(np.abs(voc) * 1e3, 4))


def stage_direct(out, device, le, rib_step=0.1 * UM):
    sim = direct_scene(le, rib_step=rib_step, min_step=min(0.1 * UM, rib_step), **RT)
    t = time.time()
    res = sim.run(device=device)
    info = run_info(sim, res, time.time() - t, device)
    _, S = res.source_spectrum("inc", monitor="rib")
    flds = eo.dft_fields(res, sim, "rib", S)
    # gap voltage at z = 0, mid-height of the electrodes: the discrete line
    # integral sum E_x dx of the E_x samples between the electrode faces
    p = P
    ym = p["slab"] + p["t_m"] / 2
    nodes = [np.asarray(a) for a in sim.grid()]
    vg = []
    for d in flds:
        lx, ly, lz = (np.asarray(d["Ex_" + k]) for k in "xyz")
        ex = (np.asarray(d["Ex"]) + 1j * np.asarray(d["Ex_im"])).reshape(len(lx), len(ly), len(lz))
        j = int(np.argmin(abs(ly - ym)))
        k = int(np.argmin(abs(lz)))
        ins = np.abs(lx) < p["gap"] / 2
        xn = nodes[0]
        dx = np.interp(lx[ins], 0.5 * (xn[1:] + xn[:-1]), np.diff(xn))
        vg.append(complex(np.sum(ex[ins, j, k] * dx)))
    vg = np.asarray(vg)
    tag = base_tag(le) + ("" if rib_step == 0.1 * UM else f"_h{rib_step * 1e9:.0f}")
    json.dump({"le": le, "rib_step": rib_step, "freqs": FREQS.tolist(), "run": info, "v_gap_per_incident": {"re": vg.real.tolist(), "im": vg.imag.tolist()}},
              open(os.path.join(out, f"direct_{tag}.json"), "w"), indent=1)
    json.dump(flds, open(os.path.join(out, f"direct_{tag}_fields.json"), "w"))
    print("direct:", json.dumps(info))
    print("|V_gap| per V/m (mm):", np.round(np.abs(vg) * 1e3, 4))


def sensor_tfln() -> dict:
    """The cross-section for the statics and the optics: the rib between two
    electrodes ("signal" on the left at 1 V, "ground1" on the right)."""
    p = P
    return {"film": p["film"], "slab": p["slab"], "width_top": p["width_top"], "sidewall": p["sidewall"], "box_thickness": p["box"],
            "substrate": 20 * UM, "cladding": 0.0, "gap": p["gap"], "ground_width": p["w_e"], "metal_thickness": p["t_m"], "metal": "Au",
            "air": 20 * UM, "two_arms": False, "rib_size": 25e-9, "metal_size": 60e-9, "max_size": 2 * UM}


def waveguide(z_range=None) -> dict:
    p = P
    h = p["film"] - p["slab"]
    wb = p["width_top"] + 2 * h / math.tan(math.radians(p["sidewall"]))
    w = {"name": "rib", "window": [-wb / 2 - 1 * UM, -1.0 * UM, wb / 2 + 1 * UM, p["slab"] + p["t_m"] + 0.5 * UM], "polarization": "te",
         "mesh_size": 0.1 * UM, "refine": [[["rib1"], 25e-9]]}
    if z_range is not None:
        w["z_range"] = list(z_range)
    return w


def stage_statics(out, device, le):
    """2-D: dn_eff/dV per length, the quasi-TEM line (C', Z0, n_m), the group
    index. 3-D (grid statics on `device`): the finite electrodes' capacitance
    and int dn_eff dz per volt. And the direct run's field, if present,
    through the same overlap (rf.route = fields, integrated along z)."""
    p = P
    g, top = p["gap"] / 2, p["slab"] + p["t_m"]
    tag = base_tag(le)
    res = {"le": le, "gap": P["gap"]}
    t = time.time()
    two = eo.run({"wavelength": LAM, "device": {"tfln": sensor_tfln()}, "rf": {"route": "fem-2d", "drive": {"signal": 1.0, "ground1": 0.0}},
                  "waveguides": [waveguide()], "checks": {"group_index": True, "diagonal_only": True},
                  "line": {"signal": "signal", "grounds": ["ground1"], "frequencies": FREQS.tolist()}})
    res["fem2d"] = {"seconds": time.time() - t, "dneff_dV_per_m": two["waveguides"]["rib"]["dneff_dV"], "dneff_dV_diagonal_only": two["waveguides"]["rib"]["dneff_dV_diagonal_only"],
                    "neff": two["waveguides"]["rib"]["neff"], "group_index": two["waveguides"]["rib"]["group_index"],
                    "C_per_m": two["line"]["C_per_m"], "Z0": two["line"]["Z0"], "n_m": two["line"]["n_m"], "capacitance_per_m_statics": two["rf"]["capacitance_per_m"]}
    print("fem-2d:", json.dumps(res["fem2d"]))
    zr = le / 2 + 15 * UM
    zl = le / 2 + 40 * UM
    zs = sorted(set(np.round(np.concatenate([np.linspace(-zl, -le / 2 - 8 * UM, 9), np.arange(-le / 2 - 8 * UM, -le / 2 + 8 * UM + 1e-12, 0.5 * UM),
                                             np.linspace(-le / 2 + 8 * UM, le / 2 - 8 * UM, max(3, int(le / (4 * UM)))),
                                             np.arange(le / 2 - 8 * UM, le / 2 + 8 * UM + 1e-12, 0.5 * UM), np.linspace(le / 2 + 8 * UM, zl, 9)]), 12).tolist()))
    tf = sensor_tfln()
    yb, yt = p["slab"], top
    solids = [{"name": "signal", "material": "Au", "rect": [-g - tf["ground_width"], yb, -g, yt], "priority": 0, "z": [-le / 2, le / 2]},
              {"name": "ground1", "material": "Au", "rect": [g, yb, g + tf["ground_width"], yt], "priority": 0, "z": [-le / 2, le / 2]}]
    spec3 = {"wavelength": LAM, "device": {"tfln": tf},
             "rf": {"route": "grid-3d", "drive": {"signal": 1.0, "ground1": 0.0},
                    "grid": {"h_fine": 40e-9, "h_coarse": 0.5 * UM, "fine": [-g - 1 * UM, -0.6 * UM, g + 1 * UM, top + 0.3 * UM], "z": zs,
                             "solids": solids, "z_sample": 0.0, "tol": 1e-8, "device": device}},
             "waveguides": [waveguide((-zr, zr))]}
    t = time.time()
    three = eo.run(spec3)
    w = three["waveguides"]["rib"]
    res["grid3d"] = {"seconds": time.time() - t, "rf": three["rf"], "capacitance": three["rf"]["capacitance"], "dneff_dV_mid": w["dneff_dV"],
                     "int_dneff_dz_per_V": w["integral"]["int_dneff_dz"], "phase_per_V": w["integral"]["phase_rad"],
                     "effective_length": w["integral"]["effective_length"]}
    print("grid-3d:", json.dumps(res["grid3d"]))
    # the same statics on the direct run's own grid lines (its staircase): separates
    # the discretisation of the direct run from the hierarchical approximations
    gl = [np.asarray(a) for a in direct_scene(le).grid()]
    xb = g + tf["ground_width"] + 10 * UM
    yb0, yb1 = -p["box"] - tf["substrate"], top + tf["air"]
    clip = lambda a, lo, hi: sorted(set([lo, hi] + [float(v) for v in a if lo < v < hi]))  # noqa: E731
    spec_f = json.loads(json.dumps(spec3))
    spec_f["rf"]["grid"].update({"x": clip(gl[0], -xb, xb), "y": clip(gl[1], yb0, yb1), "z": clip(gl[2], -zl, zl)})
    t = time.time()
    tf_ = eo.run(spec_f)
    w = tf_["waveguides"]["rib"]
    res["grid3d_fdtd_lines"] = {"seconds": time.time() - t, "rf": tf_["rf"], "capacitance": tf_["rf"]["capacitance"], "dneff_dV_mid": w["dneff_dV"],
                                "int_dneff_dz_per_V": w["integral"]["int_dneff_dz"], "effective_length": w["integral"]["effective_length"]}
    print("grid-3d on the direct grid lines:", json.dumps(res["grid3d_fdtd_lines"]))
    for var in ("", "_h50", "_h75"):
        ff = os.path.join(out, f"direct_{tag}{var}_fields.json")
        if not os.path.exists(ff):
            continue
        flds = json.load(open(ff))
        direct = []
        t = time.time()
        for d in flds:
            r = eo.run({"wavelength": LAM, "device": {"tfln": tf}, "rf": {"route": "fields", "fields": d, "grid": {"z_sample": 0.0}},
                        "waveguides": [waveguide((-zr, zr))]})["waveguides"]["rib"]
            direct.append({"int_re": r["integral"]["int_dneff_dz"], "int_im": r["integral"]["int_dneff_dz_im"], "mid_re": r["dneff_dV"], "mid_im": r["dneff_dV_im"],
                           "effective_length": r["integral"]["effective_length"]})
        res["direct_overlap" + var] = {"seconds": time.time() - t, "per_freq": direct}
        print(f"direct{var} overlap |int dn dz| per V/m:", [f"{math.hypot(q['int_re'], q['int_im']):.3e}" for q in direct])
    json.dump(res, open(os.path.join(out, f"statics_{tag}.json"), "w"), indent=1)


def stage_combine(out, les, ring_circumference=2 * math.pi * 70 * UM):
    """Hierarchical against direct: gap voltage and phase per incident V/m."""
    c0 = 299792458.0
    k0 = 2 * math.pi / LAM
    ant = json.load(open(os.path.join(out, "antenna.json")))
    cx = lambda d: np.asarray(d["re"]) + 1j * np.asarray(d["im"])  # noqa: E731
    f = np.asarray(ant["freqs"])
    w = 2 * math.pi * f
    za, voc = cx(ant["z_a"]), cx(ant["v_oc_per_incident"])
    rows = []
    for le in les:
        tag = base_tag(le)
        st = json.load(open(os.path.join(out, f"statics_{tag}.json")))
        two, three = st["fem2d"], st["grid3d"]
        # load 1: the electrodes as a lumped capacitor (3-D statics)
        zl_c = 1j / (w * three["capacitance"])
        # load 2: two open quasi-TEM stubs (2-D line), lengths from the 3-D capacitance and field
        beta = w * two["n_m"] / c0
        l_c = three["capacitance"] / (2 * two["C_per_m"])
        l_f = three["int_dneff_dz_per_V"] / (2 * two["dneff_dV_per_m"])
        zl_s = 0.5j * two["Z0"] / np.tan(beta * l_c)
        # gap voltage (left electrode minus right: minus the port voltage)
        vg_c = -voc * zl_c / (za + zl_c)
        vg_s = -voc * zl_s / (za + zl_s)
        ph_c = k0 * three["int_dneff_dz_per_V"] * vg_c
        ph_s = k0 * two["dneff_dV_per_m"] * vg_s * 2 * np.tan(beta * l_f) / beta
        fl = st.get("grid3d_fdtd_lines")
        ph_cf = k0 * fl["int_dneff_dz_per_V"] * (-voc * (1j / (w * fl["capacitance"])) / (za + 1j / (w * fl["capacitance"]))) if fl else None
        row = {"le": le, "freqs": f.tolist(), "capacitance": three["capacitance"], "effective_length": three["effective_length"],
               "v_gap_lumped": np.abs(vg_c).tolist(), "v_gap_stub": np.abs(vg_s).tolist(),
               "phase_lumped": np.abs(ph_c).tolist(), "phase_stub": np.abs(ph_s).tolist()}
        ph_best = ph_s
        for var in ("", "_h50", "_h75"):
            dfile = os.path.join(out, f"direct_{tag}{var}.json")
            if not (os.path.exists(dfile) and "direct_overlap" + var in st):
                continue
            dj = json.load(open(dfile))
            vg_d = cx(dj["v_gap_per_incident"])
            ph_d = k0 * np.asarray([q["int_re"] + 1j * q["int_im"] for q in st["direct_overlap" + var]["per_freq"]])
            sfx = var.replace("_", "_cells_") if var else ""
            row.update({f"v_gap_direct{sfx}": np.abs(vg_d).tolist(), f"phase_direct{sfx}": np.abs(ph_d).tolist(),
                        f"v_gap_lumped_vs_direct{sfx}": (np.abs(vg_c) / np.abs(vg_d) - 1).tolist(), f"v_gap_stub_vs_direct{sfx}": (np.abs(vg_s) / np.abs(vg_d) - 1).tolist(),
                        f"phase_lumped_vs_direct{sfx}": (np.abs(ph_c) / np.abs(ph_d) - 1).tolist(), f"phase_stub_vs_direct{sfx}": (np.abs(ph_s) / np.abs(ph_d) - 1).tolist(),
                        f"phase_per_gap_volt_statics_vs_direct{sfx}": (np.abs(ph_c / vg_c) / np.abs(ph_d / vg_d) - 1).tolist(),
                        f"rf_phase_lumped_minus_direct_deg{sfx}": np.degrees(np.angle(ph_c / ph_d)).tolist(),
                        f"v_gap_rf_phase_lumped_minus_direct_deg{sfx}": np.degrees(np.angle(vg_c / vg_d)).tolist(),
                        f"phase_lumped_fdtd_lines_vs_direct{sfx}": (np.abs(ph_cf) / np.abs(ph_d) - 1).tolist() if ph_cf is not None else None,
                        f"direct_run{sfx}": dj["run"]})
            if not var:
                ph_best = ph_d
        # a ring of the given circumference with this electrode on it: shift per V/m
        ng = two["group_index"]
        row["ring_circumference"] = ring_circumference
        row["ring_shift_pm_per_V_per_m"] = (LAM * np.abs(ph_best) / k0 / (ng * ring_circumference) * 1e12).tolist()
        rows.append(row)
        print(json.dumps({k: (np.round(v, 4).tolist() if isinstance(v, list) and k != "freqs" else v) for k, v in row.items() if not k.startswith("direct_run")}))
    json.dump({"antenna": {k: ant[k] for k in ("transmit", "receive")}, "rows": rows}, open(os.path.join(out, "combined.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["report", "run", "dump-meshes"])
    ap.add_argument("--stage", choices=["antenna", "direct", "statics", "combine"])
    ap.add_argument("--le", type=float, default=100e-6)
    ap.add_argument("--les", default="100e-6", help="electrode lengths for combine, comma separated")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=".")
    ap.add_argument("--run-time", type=float, default=None)
    ap.add_argument("--rib-step", type=float, default=0.1 * UM)
    ap.add_argument("--gap", type=float, default=None, help="electrode gap (m) instead of 5 um")
    ap.add_argument("--meshes", default=None, help="frozen meshes (JSON) of the scenes, as dump-meshes writes them")
    ap.add_argument("--scenes", default="20e-6:1e-7:5e-6,100e-6:1e-7:5e-6,400e-6:1e-7:5e-6,20e-6:5e-8:5e-6,187.37e-6:1e-7:3.8374e-6")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.run_time:
        RT["run_time"] = args.run_time
    if args.gap:
        P["gap"] = args.gap
    if args.meshes and os.path.exists(args.meshes) and args.what != "dump-meshes":
        MESHES.update(json.load(open(args.meshes)))
    if args.what == "dump-meshes":
        # the grids of the given scenes (lists "le:rib_step:gap"), to rerun them exactly with --meshes
        d = json.load(open(args.meshes)) if args.meshes and os.path.exists(args.meshes) else {}
        d["antenna"] = antenna_scene(False).frozen_mesh()
        for item in args.scenes.split(","):
            le, rs, gap = (float(v) for v in item.split(":"))
            P["gap"] = gap
            d[scene_key("direct", le, rs)] = direct_scene(le, rib_step=rs, min_step=min(0.1 * UM, rs)).frozen_mesh()
        P["gap"] = 5 * UM
        json.dump(d, open(args.meshes, "w"))
        print(", ".join(f"{k}: {[len(d[k][a]) for a in 'xyz']}" for k in d))
        return
    if args.what == "report":
        report(antenna_scene(False), "antenna, transmit")
        report(antenna_scene(True), "antenna, receive")
        report(direct_scene(args.le), f"direct, L_e = {args.le * 1e6:.0f} um")
        return
    if args.stage == "antenna":
        stage_antenna(args.out, args.device)
    elif args.stage == "direct":
        stage_direct(args.out, args.device, args.le, args.rib_step)
    elif args.stage == "statics":
        stage_statics(args.out, args.device, args.le)
    elif args.stage == "combine":
        stage_combine(args.out, [float(v) for v in args.les.split(",")])


if __name__ == "__main__":
    main()
