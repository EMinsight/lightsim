"""Write docs/quantum/benchmarks.md (through speed_report.py) and docs/quantum/validation.md
from benchmarks/quantum/results/*.json.

    python benchmarks/quantum/report.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "benchmarks" / "quantum" / "results"
DEVICES = [
    ("linux_x86_64_rtxpro6000", "RTX PRO 6000 host", "x86_64 Linux, 128 CPU cores, NVIDIA RTX PRO 6000 Blackwell (96 GB)"),
    ("linux_aarch64_gb10", "GB10 host", "aarch64 Linux, 20 CPU cores (Grace), NVIDIA GB10 (121 GB unified memory)"),
    ("macos_arm64", "Apple M1 Pro", "macOS, 10 CPU cores, no GPU"),
]


def load(prefix, tag):
    p = RES / f"{prefix}_{tag}.json"
    return json.loads(p.read_text()) if p.exists() else None


def validation_md():
    out = ["# Validation", ""]
    out += [
        "`lightsim quantum validate` runs every case below on the CPU; `--gpu N` adds the GPU cases",
        "(every GPU result against the CPU reference). `cargo test -p lightsim-quantum` runs the same",
        "suite plus unit tests; `python -m pytest python/tests` runs the Python tests, the cross-checks",
        "against The Walrus, Strawberry Fields and Perceval (when installed), the three lightsim",
        "connections ([guide/lightsim.md](guide/lightsim.md)), the gradient cross-checks against MrMustard",
        "(when installed) and the inverse-design chain through lightsim (when installed); see",
        "[modules/differentiable.md](modules/differentiable.md). The `gradient` cases compare tape",
        "gradients with central finite differences: their value is the largest error relative to the",
        "largest derivative.",
        "",
        "## Results per machine",
        "",
        "| machine | CPU cases | GPU cases | Python tests |",
        "|---|---|---|---|",
    ]
    ref = None
    gpu_cases = {}
    for tag, name, _ in DEVICES:
        v = load("validate", tag)
        if v is None:
            continue
        cpu = [c for c in v["cases"] if not c["group"].startswith("gpu")]
        gpu = [c for c in v["cases"] if c["group"].startswith("gpu")]
        py = (RES / f"pytest_{tag}.txt").read_text().strip().splitlines()[-1] if (RES / f"pytest_{tag}.txt").exists() else "–"
        g = f"{sum(c['passed'] for c in gpu)} / {len(gpu)} passed" if gpu else "–"
        out.append(f"| {name} | {sum(c['passed'] for c in cpu)} / {len(cpu)} passed | {g} | {py} |")
        if ref is None:
            ref = cpu
        if gpu:
            gpu_cases[name] = gpu
    out.append("")
    if ref:
        out += ["## CPU cases", "", "| group | case | value | reference | error | tolerance |", "|---|---|---|---|---|---|"]
        for c in ref:
            out.append(f"| {c['group']} | {c['name']} | {c['value']:.10g} | {c['reference']:.10g} | {c['error']:.1e} | {c['tolerance']:.0e} |")
        out.append("")
    for name, cases in gpu_cases.items():
        out += [f"## GPU cases: {name}", "", "| case | value | error | tolerance |", "|---|---|---|---|"]
        for c in cases:
            out.append(f"| {c['name']} | {c['value']:.3e} | {c['error']:.1e} | {c['tolerance']:.1e} |")
        out.append("")
    out += [
        "## Notes",
        "",
        "* Permanents of random complex matrices cancel heavily, so double-precision results carry a",
        "  relative error that grows with n; the CPU's Glynn and Ryser sums are used to estimate it and",
        "  the GPU must agree with the CPU within ten times that spread.",
        "* The SFWM purity case compares with the ~0.92 that Helt et al. report for a single ring with",
        "  equal linewidths; lightsim.quantum finds 0.917 at the best pulse duration of its scan.",
        "* The PNR normalisation case sums a truncated distribution (cutoff 12), so its tolerance is",
        "  the size of the tail.",
    ]
    (ROOT / "docs" / "quantum" / "validation.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    import speed_report

    speed_report.main()
    validation_md()
    print("wrote docs/quantum/benchmarks.md and docs/quantum/validation.md")
