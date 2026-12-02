"""Half-wave dipole: lightsim against NEC2 (nec2c) and lightsim's own Hallen
method-of-moments reference, for the same length and wire radius.

NEC2 is an external program (nec2c, a C translation of the public-domain
NEC2; GPL-3.0); it is run as a separate executable when present and nothing
of it is part of lightsim. The lightsim dipole is the one of the validation
case `rf_dipole`: one line of held E samples (equivalent radius 0.1967 h from
the static solve on the grid), a lumped port across a 10 mm gap.

    python benchmarks/rf/compare_nec2.py --nec2c /path/to/nec2c [--device cuda:0] [--steps 5e-3,2.5e-3] [--out file.json]
"""
import argparse
import json
import os
import subprocess
import tempfile

import numpy as np

C0 = 299792458.0


def nec2(nec2c, length, radius, freqs, nseg):
    nseg = nseg + 1 - nseg % 2  # odd: a centre segment for the source
    f0, df = freqs[0] / 1e6, (freqs[1] - freqs[0]) / 1e6
    deck = "\n".join([
        "CM half-wave dipole, delta-gap source on the centre segment",
        "CE",
        f"GW 1 {nseg} 0 0 {-length / 2:.9e} 0 0 {length / 2:.9e} {radius:.9e}",
        "GE 0",
        f"EX 0 1 {(nseg + 1) // 2} 0 1.0 0.0",
        f"FR 0 {len(freqs)} 0 0 {f0:.6f} {df:.6f}",
        "XQ",
        "EN",
    ]) + "\n"
    with tempfile.TemporaryDirectory() as d:
        inp, out = os.path.join(d, "dipole.nec"), os.path.join(d, "dipole.out")
        open(inp, "w").write(deck)
        subprocess.run([nec2c, "-i", inp, "-o", out], check=True, capture_output=True)
        lines = open(out).read().splitlines()
    z = []
    for i, ln in enumerate(lines):
        if "ANTENNA INPUT PARAMETERS" in ln:
            # header lines, then: tag seg V(re im) I(re im) Z(re im) Y(re im) power
            for row in lines[i + 1:i + 8]:
                parts = row.split()
                if len(parts) >= 9 and parts[0].isdigit() and parts[1].isdigit():
                    vals = [float(p) for p in parts[2:]]
                    z.append(complex(vals[4], vals[5]))
                    break
    return np.asarray(z), nseg, deck


def resonance(freqs, x, r):
    i = int(np.argmax(np.sign(x[:-1]) != np.sign(x[1:])))
    t = x[i] / (x[i] - x[i + 1])
    return freqs[i] + t * (freqs[i + 1] - freqs[i]), r[i] + t * (r[i + 1] - r[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nec2c", required=True)
    ap.add_argument("--device", default=None, help="also run lightsim on this device")
    ap.add_argument("--steps", default="5e-3", help="lightsim cell sizes (m), comma-separated")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    length = 0.15
    freqs = np.linspace(0.8e9, 1.1e9, 61)
    rows = []
    for h in [float(s) for s in a.steps.split(",")]:
        radius = 0.1967 * h
        row = {"h": h, "radius": radius, "length": length}
        for nseg in (31, 61):
            z, ns, _ = nec2(a.nec2c, length, radius, freqs, nseg)
            fr, rr = resonance(freqs, z.imag, z.real)  # NEC2: engineering convention R + jX
            row[f"nec2_{ns}seg"] = {"resonance": fr, "r_at_resonance": rr, "z_re": z.real.tolist(), "z_im": z.imag.tolist(), "segment_over_radius": length / ns / radius}
        if a.device:
            import lightsim as ls
            from lightsim import rf

            sim = ls.Simulation(min=[-0.15, -0.15, -0.2], max=[0.15, 0.15, 0.2], mesh=ls.UniformMesh(h), run_time=25e-9)
            sim.add_medium(rf.Metal("wire"))
            g = 10e-3
            sim.add_structure(ls.Box([0, 0, -length / 2], [0, 0, -g / 2]), "wire")
            sim.add_structure(ls.Box([0, 0, g / 2], [0, 0, length / 2]), "wire")
            sim.add_port(rf.LumpedPort("feed", [0, 0, -g / 2], [0, 0, g / 2], "z", freqs, signal=ls.GaussianPulse(0.95e9, 0.6e9)))
            r = sim.run(device=a.device)
            zl = np.conj(rf.input_impedance(r, "feed"))  # to R + jX
            fr, rr = resonance(freqs, zl.imag, zl.real)
            row["lightsim"] = {"resonance": fr, "r_at_resonance": rr, "z_re": zl.real.tolist(), "z_im": zl.imag.tolist(), "backend": r.stats["backend"], "seconds": r.stats["seconds"], "device": a.device}
        rows.append(row)
        print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if not isinstance(vv, list)}) for k, v in row.items()}), flush=True)
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)
    print("## done nec2")


if __name__ == "__main__":
    main()
