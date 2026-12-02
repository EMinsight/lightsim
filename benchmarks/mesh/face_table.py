"""Tables of results/face_placement_*.jsonl (face_placement.py): the largest
error over the structure offsets for each polarisation, and the worst of the
two, per mesh setting and face placement.

    python3 benchmarks/mesh/face_table.py [results/face_placement_xsec.jsonl] [results/face_placement_fdtd_*.jsonl]
"""
import json
import sys
from collections import defaultdict


def main(paths):
    rows = [json.loads(line) for p in paths for line in open(p)]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["case"], r.get("xfine", None))].append(r)
    for (case, xf), rs in groups.items():
        pols = sorted({r["pol"] for r in rs}, key=lambda p: (p not in ("E parallel", "TE0"), p))
        modes = [m for m in ("node", "centre", "free", "quarter_dense", "quarter_light") if any(r["mode"] == m for r in rs)]
        title = case + (f", cells along the guide {xf:g}x finer" if xf and xf > 1 else "")
        print(f"\n### {title}\n")
        print("| cells per wavelength | " + " | ".join(f"{m}: {' / '.join(pols)} (worst)" for m in modes) + " |")
        print("|---|" + "---|" * len(modes))
        for spw in sorted({r["spw"] for r in rs}):
            cells = []
            for m in modes:
                sel = [r for r in rs if r["spw"] == spw and r["mode"] == m]
                if not sel:
                    cells.append("")
                    continue
                e = [max(abs(r["error"]) for r in sel if r["pol"] == p) for p in pols if any(r["pol"] == p for r in sel)]
                cells.append(" / ".join(f"{v:.1e}" for v in e) + f" (**{max(e):.1e}**)")
            print(f"| {spw:g} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(sys.argv[1:] or ["benchmarks/mesh/results/face_placement_xsec.jsonl"])
