#!/usr/bin/env python3
"""Which functions of two SPIR-V modules differ (a diagnostic; the gate is `cmp`).

Usage: spvcmp.py A.spv B.spv

Disassembles both modules with `spirv-dis` (SPIRV-Tools) and compares every
function body with result ids renumbered per function in order of appearance,
so a different id allocation alone is not a difference. Names (`OpName`) and
other module-level instructions are not compared: when `cmp` reports two
modules different but this reports no differing function, the difference is in
names, entry-point declarations, types or decorations.
Exit status 0 when no function differs, 1 otherwise.
"""
import re
import subprocess
import sys


def funcs(path):
    txt = subprocess.run(["spirv-dis", "--raw-id", path], capture_output=True, text=True, check=True).stdout
    names = dict(re.findall(r'OpName (%\d+) "([^"]+)"', txt))
    names.update(re.findall(r'OpEntryPoint \w+ (%\d+) "([^"]+)"', txt))
    out, cur, body = {}, None, []
    for line in txt.splitlines():
        m = re.match(r'\s*(%\d+) = OpFunction ', line)
        if m:
            cur, body = names.get(m.group(1), m.group(1)), []
        if cur is not None:
            body.append(line)
            if line.strip() == "OpFunctionEnd":
                ids = {}
                out[cur] = "\n".join(" ".join(re.sub(r"%\d+", lambda mm: ids.setdefault(mm.group(0), f"%v{len(ids)}"), l).split()) for l in body)
                cur = None
    return out


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    a, b = funcs(sys.argv[1]), funcs(sys.argv[2])
    diff = sorted(n for n in set(a) | set(b) if a.get(n) != b.get(n))
    print(f"functions: {len(a)} vs {len(b)}; differing: {len(diff)}")
    for n in diff:
        print(f"  {n}")
    sys.exit(1 if diff else 0)


if __name__ == '__main__':
    main()
