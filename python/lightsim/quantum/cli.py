"""``python -m lightsim.quantum validate``: the validation suite from Python."""

from __future__ import annotations

import sys

from .api import validate


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] != "validate":
        print("usage: python -m lightsim.quantum validate [FILTER]")
        return 2
    r = validate(sys.argv[2] if len(sys.argv) > 2 else None)
    for c in r["cases"]:
        print(f"{'PASS' if c['passed'] else 'FAIL'} [{c['group']}] {c['name']}: {c['value']:.6g} vs {c['reference']:.6g}")
    print(f"{r['passed']} passed, {r['failed']} failed")
    return 0 if r["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
