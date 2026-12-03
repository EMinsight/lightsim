"""Write docs/quantum/benchmarks.md from benchmarks/quantum/results/speed_<host>_<env>.json
(benchmarks/quantum/speed.py) and bench_<host>.json (`lightsim quantum bench`).

    python benchmarks/quantum/speed_report.py
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "benchmarks" / "quantum" / "results"
HOSTS = [
    ("linux_x86_64_rtxpro6000", "RTX PRO 6000 host", "AMD Threadripper, 64 cores (128 threads), NVIDIA RTX PRO 6000 Blackwell 96 GB"),
    ("linux_aarch64_gb10", "GB10 host", "NVIDIA GB10: 20 Arm cores (10 Cortex-X925 + 10 Cortex-A725), 121 GB unified memory"),
]
ENVS = ["lq", "ref", "pq", "pqgrad", "pqfock", "mmfock", "mmgrad", "sfgrad", "gpu", "gpurec", "gpupq", "gpummfock", "gpummgrad", "gpusf"]
MISMATCH = 1e-2  # results further apart than this are reported as excluded, not timed (the broken ones were off by 1e2 and more)

FAMILIES = [
    ("Permanents", ["permanent", "permanent_repeated"]),
    ("Hafnians, loop hafnians and torontonians", ["hafnian", "loop_hafnian", "torontonian"]),
    ("Full boson-sampling distributions", ["distribution"]),
    ("Gaussian boson sampling probabilities", ["threshold_distribution", "pnr_probability"]),
    ("Fock representation of Gaussian states", ["fock_state_vector", "fock_density_matrix"]),
    ("Heralded state preparation (value)", ["heralded_value"]),
    ("Value and gradient of a heralded-state figure of merit", ["heralded_gradient_pure", "heralded_gradient_lossy"]),
]
TITLES = {
    "permanent": "Permanent of an n x n complex Gaussian matrix",
    "permanent_repeated": "Permanent of an 8 x 8 matrix with repeated rows and columns (N photons, bunched)",
    "hafnian": "Hafnian of an n x n complex symmetric matrix",
    "loop_hafnian": "Loop hafnian of an n x n complex symmetric matrix",
    "torontonian": "Torontonian of a lossy GBS state (2m x 2m)",
    "distribution": "All output probabilities of N single photons in 2N modes (Haar interferometer)",
    "threshold_distribution": "All 2^m threshold-detector click probabilities of a GBS state",
    "pnr_probability": "One photon-number probability (one photon per mode) of a displaced GBS state",
    "fock_state_vector": "Fock state vector of a pure displaced GBS state (box cutoff)",
    "fock_density_matrix": "Fock density matrix of a lossy displaced GBS state (box cutoff)",
    "heralded_value": "Heralded-state fidelity, lossy (10 %): squeezed inputs, number-resolving heralds",
    "heralded_gradient_pure": "Value and gradient of the heralded-state fidelity, pure state",
    "heralded_gradient_lossy": "Value and gradient of the heralded-state fidelity, lossy (10 %)",
}


def fmt_t(x):
    if x is None:
        return "–"
    if x < 1e-3:
        return f"{x * 1e6:.0f} µs"
    if x < 1:
        return f"{x * 1e3:.1f} ms"
    return f"{x:.2f} s"


def fmt_r(x):
    if x is None:
        return "–"
    return f"{x:.1f}x" if x < 10 else f"{x:.0f}x"


def size_key(s):
    return json.dumps(s, sort_keys=True)


def size_label(s):
    s = dict(s)
    s.pop("outcomes", None)
    return ", ".join(f"{k} {v}" for k, v in s.items())


def load_host(tag):
    rows, info = [], {}
    for env in ENVS:
        p = RES / f"speed_{tag}_{env}.json"
        if p.exists():
            d = json.loads(p.read_text())
            info[env] = d.get("info", {})
            for r in d["rows"]:
                if r["device"] == "cpu-fallback":
                    continue  # a GPU environment whose framework saw no GPU: not a GPU measurement
                r["env"] = env
                rows.append(r)
    # one row per (workload, size, tool, device): the first environment that measured it
    seen, out = set(), []
    for r in rows:
        sz = {k: v for k, v in r["size"].items() if k != "outcomes"}
        key = (r["workload"], size_key(sz), r["tool"], r["device"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out, info


def lq_time(rows, w, sk, device="cpu"):
    for r in rows:
        if r["workload"] == w and size_key(r["size"]) == sk and r["tool"] == "lightsim.quantum" and r["device"] == device:
            return r["median_s"]
    # sizes recorded with extra fields (outcomes) on the lightsim.quantum row
    for r in rows:
        if r["workload"] == w and r["tool"] == "lightsim.quantum" and r["device"] == device:
            rs = dict(r["size"])
            rs.pop("outcomes", None)
            if size_key(rs) == sk:
                return r["median_s"]
    return None


def bad(r):
    return r.get("diff") is not None and r["diff"] > MISMATCH


def ratios(rows):
    """{(workload, tool, device): [(size, ratio)]} against lightsim.quantum on the CPU (and GPU)."""
    out = defaultdict(list)
    for r in rows:
        if r["tool"] == "lightsim.quantum" or bad(r):
            continue
        sz = dict(r["size"])
        sz.pop("outcomes", None)
        sk = size_key(sz)
        base_dev = "gpu" if r["device"] == "gpu" else "cpu"
        t0 = lq_time(rows, r["workload"], sk, base_dev) or (lq_time(rows, r["workload"], sk, "cpu") if base_dev == "gpu" else None)
        if t0:
            out[(r["workload"], r["tool"], r["device"])].append((sz, r["median_s"] / t0))
    return out


def short(w):
    return {
        "permanent": "permanents",
        "permanent_repeated": "repeated-row permanents",
        "hafnian": "hafnians",
        "loop_hafnian": "loop hafnians",
        "torontonian": "torontonians",
        "distribution": "distributions",
        "threshold_distribution": "threshold distributions",
        "pnr_probability": "photon-number probabilities",
        "fock_state_vector": "Fock state vectors",
        "fock_density_matrix": "Fock density matrices",
        "heralded_value": "heralded values",
        "heralded_gradient_pure": "pure-state gradients",
        "heralded_gradient_lossy": "lossy gradients",
    }[w]


def size_range(sizes):
    keys = list(sizes[0].keys())
    k = keys[-1] if len(keys) > 1 and keys[0] == "matrix" else keys[0]
    vals = [s[k] for s in sizes]
    lo, hi = min(vals), max(vals)
    return f"{k} {lo}" if lo == hi else f"{k} {lo}-{hi}"


def summary_lines(host_rows):
    lines = []
    for fam, ws in FAMILIES:
        parts = []
        slower = []
        for tag, name, _ in HOSTS:
            rows = host_rows.get(tag)
            if not rows:
                continue
            rat = ratios(rows)
            per_tool = defaultdict(list)
            for (w, tool, dev), lst in rat.items():
                if w in ws and dev == "cpu":
                    per_tool[tool] += [x for _, x in lst]
                    lose = [(s, x) for s, x in lst if x < 1]
                    if lose:
                        f = [1 / x for _, x in lose]
                        rng = f"{min(f):.1f}x" if len(f) == 1 else f"{min(f):.1f}-{max(f):.1f}x"
                        slower.append(f"{tool} on {short(w)} at {size_range([s for s, _ in lose])} on the {name} ({rng} faster)")
            if per_tool:
                bits = [(f"{min(v):.1f}-{max(v):.0f}x" if max(v) >= 10 else f"{min(v):.1f}-{max(v):.1f}x") + f" vs {t}" for t, v in sorted(per_tool.items())]
                parts.append(f"{name}: " + ", ".join(bits))
        if parts:
            s = f"* **{fam}** (CPU against CPU, same cores): " + "; ".join(parts) + "."
            if slower:
                s += " **Slower:** " + "; ".join(slower) + "."
            lines.append(s)
    return lines


def gpu_summary_lines(host_rows):
    """GPU rows: theirs against our GPU where we have one (like for like), else
    against our CPU (a separate statement); our GPU against our CPU."""
    lines = []
    for tag, name, _ in HOSTS:
        rows = host_rows.get(tag)
        if not rows:
            continue
        like, cross, own = defaultdict(list), defaultdict(list), defaultdict(list)
        for r in rows:
            if r["device"] != "gpu" or bad(r):
                continue
            sz = {k: v for k, v in r["size"].items() if k != "outcomes"}
            sk = size_key(sz)
            if r["tool"] == "lightsim.quantum":
                c = lq_time(rows, r["workload"], sk, "cpu")
                if c:
                    own[r["workload"]].append(c / r["median_s"])
                continue
            g = lq_time(rows, r["workload"], sk, "gpu")
            c = lq_time(rows, r["workload"], sk, "cpu")
            if g:
                like[(r["workload"], r["tool"])].append(r["median_s"] / g)
            elif c:
                cross[(r["workload"], r["tool"])].append(r["median_s"] / c)
        fmt = lambda v: f"{min(v):.2g}-{max(v):.2g}x"  # noqa: E731
        if own:
            lines.append(f"* **{name}, lightsim.quantum GPU against lightsim.quantum CPU** (same sizes): " + "; ".join(f"{TITLES[w].split(' (')[0].lower()}: {fmt(v)}" for w, v in own.items()) + ".")
        if like:
            lines.append(f"* **{name}, GPU against GPU:** " + "; ".join(f"{TITLES[w].split(' (')[0].lower()}: {fmt(v)} vs {t}" for (w, t), v in like.items()) + ".")
        if cross:
            lines.append(f"* **{name}, other packages on the GPU against lightsim.quantum on the CPU** (lightsim.quantum has no GPU path for these; not a like-for-like comparison): " + "; ".join(f"{TITLES[w].split(' (')[0].lower()}: {fmt(v)} vs {t}" for (w, t), v in cross.items()) + ".")
    return lines


def table(rows, w, gpu=False):
    sizes = []
    for r in rows:
        if r["workload"] == w:
            sz = dict(r["size"])
            sz.pop("outcomes", None)
            if sz not in sizes:
                sizes.append(sz)
    tools = []
    for r in rows:
        if r["workload"] == w and r["tool"] != "lightsim.quantum":
            key = (r["tool"], r["device"])
            if key not in tools:
                tools.append(key)
    has_gpu_lq = any(r["workload"] == w and r["tool"] == "lightsim.quantum" and r["device"] == "gpu" for r in rows)
    head = "| size | lightsim.quantum CPU |" + (" lightsim.quantum GPU |" if has_gpu_lq else "")
    sep = "|---|---|" + ("---|" if has_gpu_lq else "")
    for t, d in tools:
        head += f" {t}{' GPU' if d == 'gpu' else ''} | ratio |"
        sep += "---|---|"
    out = [head, sep]
    for sz in sizes:
        sk = size_key(sz)
        t0 = lq_time(rows, w, sk)
        line = f"| {size_label(sz)} | {fmt_t(t0)} |"
        if has_gpu_lq:
            line += f" {fmt_t(lq_time(rows, w, sk, 'gpu'))} |"
        for t, d in tools:
            r = next((r for r in rows if r["workload"] == w and r["tool"] == t and r["device"] == d and size_key({k: v for k, v in r["size"].items() if k != "outcomes"}) == sk), None)
            if r is None:
                line += " – | – |"
            elif bad(r):
                line += f" {fmt_t(r['median_s'])} | result differs ({r['diff']:.0e}): excluded |"
            else:
                base = lq_time(rows, w, sk, "gpu") if (d == "gpu" and has_gpu_lq) else t0
                line += f" {fmt_t(r['median_s'])} | {fmt_r(r['median_s'] / base) if base else '–'} |"
        out.append(line)
    return out


SCALING_TITLES = {
    "permanent": ("Permanent (Glynn, Gray-code chunks)", "n"),
    "hafnian": ("Hafnian (Schur recursion)", "vertices"),
    "loop_hafnian": ("Loop hafnian (Schur recursion)", "vertices"),
    "torontonian": ("Torontonian (recursive factorisations)", "modes"),
    "permanent_repeated": ("Repeated-row permanent (Glynn over multiplicities), 8 x 8", "photons"),
    "distribution": ("Full distribution (SLOS), N photons in 2N modes", "photons"),
    "threshold_distribution": ("Threshold distribution (2^m click patterns)", "modes"),
}


def load_of(r, when):
    """Load average recorded with a scaling row (older files: load_before;
    newer ones: quiet_before, from benchmarks/quantum/quiet.py)."""
    if f"load_{when}" in r:
        return r[f"load_{when}"]
    return r.get(f"quiet_{when}", {}).get("load1", float("nan"))


def scaling_lines():
    """Strong and weak scaling tables from results/scaling_<host>.json."""
    out = []
    for tag, name, _ in HOSTS:
        p = RES / f"scaling_{tag}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        info = d.get("info", {})
        out += [f"### {name}", "", f"Cores, in the order threads are added: {info.get('cores')}. Thread pools: {info.get('pools')}.", ""]
        by = defaultdict(list)
        for r in d["rows"]:
            by[(r["kernel"], r["mode"])].append(r)
        for k, (title, unit) in SCALING_TITLES.items():
            strong = sorted(by.get((k, "strong"), []), key=lambda r: r["threads"])
            weak = sorted(by.get((k, "weak"), []), key=lambda r: r["threads"])
            if not strong:
                continue
            t1 = strong[0]["median_s"]
            out += [f"**{title}**, strong scaling at {strong[0]['size']} {unit}:", "",
                    "| threads | time | speed-up | efficiency | load before / after |", "|---|---|---|---|---|"]
            for r in strong:
                sp = t1 / r["median_s"]
                out.append(f"| {r['threads']} | {fmt_t(r['median_s'])} | {sp:.1f} | {100 * sp / r['threads']:.0f} % | {load_of(r, 'before'):.1f} / {load_of(r, 'after'):.1f} |")
            out.append("")
            if weak:
                w0 = weak[0]
                out += [f"Weak scaling (one more {unit[:-1] if unit.endswith('s') else unit} per doubling of the threads; efficiency = T(1 thread) x work ratio / (threads x T)):", "",
                        "| threads | size | time | efficiency |", "|---|---|---|---|"]
                work = WORK.get(k)
                for r in weak:
                    ratio = work(r["size"]) / work(w0["size"]) if work else 1.0
                    eff = w0["median_s"] * ratio / (r["threads"] * r["median_s"])
                    out.append(f"| {r['threads']} | {r['size']} | {fmt_t(r['median_s'])} | {100 * eff:.0f} % |")
                out.append("")
    return out


WORK = {
    "permanent": lambda n: n * 2.0 ** (n - 1),
    "hafnian": lambda d: (d / 2) ** 2 * 2.0 ** (d / 2),
    "loop_hafnian": lambda d: (d / 2) ** 2 * 2.0 ** (d / 2),
    "torontonian": lambda m: m * 2.0 ** m,
    "threshold_distribution": lambda m: m * 2.0 ** m,
}


def crossover_lines():
    """Fastest hafnian algorithm by size and structure, from results/crossover_<host>_t<threads>.json."""
    out = []
    for tag, name, _ in HOSTS:
        for p in sorted(RES.glob(f"crossover_{tag}_t*.json")):
            d = json.loads(p.read_text())
            thr = d.get("info", {}).get("rayon_threads")
            best = defaultdict(dict)
            auto = {}
            worst_err = defaultdict(float)
            for r in d["rows"]:
                if r["kernel"] not in ("hafnian", "loop_hafnian"):
                    continue
                key = (r["kernel"], r["dim"])
                if r["method"] == "auto":
                    auto.setdefault(key, []).append(r)
                    continue
                cur = best[key].get(r["kind"])
                if cur is None or r["median_s"] < cur[1]:
                    best[key][r["kind"]] = (r["method"], r["median_s"])
                if r.get("rel_err_vs_matchings") is not None and r["method"] != "matchings":
                    worst_err[r["method"]] = max(worst_err[r["method"]], r["rel_err_vs_matchings"])
            if not best:
                continue
            out += [f"**{name}, {thr} thread(s)**: fastest algorithm by size (over the matrix structures {', '.join(sorted({k for v in best.values() for k in v}))}); `auto` time relative to the fastest, worst structure:", "",
                    "| kernel | vertices | fastest (structures) | auto / fastest, worst |", "|---|---|---|---|"]
            for (k, dim) in sorted(best):
                counts = defaultdict(int)
                for m, _ in best[(k, dim)].values():
                    counts[m] += 1
                ratios = [a["median_s"] / best[(k, dim)][a["kind"]][1] for a in auto.get((k, dim), []) if a["kind"] in best[(k, dim)]]
                fastest = ", ".join(f"{m} ({c})" for m, c in sorted(counts.items(), key=lambda x: -x[1]))
                worst = f"{max(ratios):.2f}" if ratios else "–"
                out.append(f"| {k.replace('_', ' ')} | {dim} | {fastest} | {worst} |")
            out += ["", "Largest relative error against the exact sum over matchings: " + ", ".join(f"{m} {e:.1e}" for m, e in sorted(worst_err.items())) + ".", ""]
    return out


def generality_lines():
    """Worst cases of the old/new comparison, from results/generality_<host>_{old,new}.json."""
    out = []
    for tag, name, _ in HOSTS:
        po, pn = RES / f"generality_{tag}_old.json", RES / f"generality_{tag}_new.json"
        if not (po.exists() and pn.exists()):
            continue
        old = {r["case"]: r for r in json.loads(po.read_text())["rows"]}
        rows = []
        for r in json.loads(pn.read_text())["rows"]:
            o = old.get(r["case"])
            if o:
                rows.append((r["median_s"] / o["median_s"], r["case"], o["median_s"], r["median_s"]))
        rows.sort(reverse=True)
        slower = [x for x in rows if x[0] > 1.05]
        out += [f"**{name}**: {len(rows)} cases, {len(slower)} more than 5 % slower than before the speed work; median ratio {statistics.median(x[0] for x in rows):.2f}. Slowest relative to before:", "",
                "| new / old | before | now | case |", "|---|---|---|---|"]
        for ratio, case, to, tn in rows[:8]:
            out.append(f"| {ratio:.2f} | {fmt_t(to)} | {fmt_t(tn)} | {case} |")
        out.append("")
    return out


def main():
    host_rows, host_info = {}, {}
    for tag, _, _ in HOSTS:
        rows, info = load_host(tag)
        if rows:
            host_rows[tag], host_info[tag] = rows, info
    out = ["# Benchmarks", ""]
    out += ["## Summary", "",
            "Speed-up = the other package's median time divided by lightsim.quantum's, same input, same machine, the same CPU cores and thread count for every package (results checked equal first). Ranges run over the sizes of each workload.", ""]
    out += summary_lines(host_rows)
    out += ["", "SUMMARY_NOTES", ""]
    out += ["## Method", "", "METHOD", ""]
    out += ["| host | hardware | threads given to every package | load average before / after (per environment) |", "|---|---|---|---|"]
    for tag, name, hw in HOSTS:
        info = host_info.get(tag)
        if not info:
            continue
        thr = next((i.get("threads") for i in info.values() if i.get("threads")), "?")
        loads = ", ".join(f"{e}: {i.get('load_before', 0):.1f}/{i.get('load_after', 0):.1f}" for e, i in info.items() if i.get("load_before") is not None)
        out.append(f"| {name} | {hw} | {thr} (pinned) | {loads} |")
    out += ["", "Package versions (each environment is separate; lightsim.quantum is the same wheel in all of them):", "", "| host | environment | versions |", "|---|---|---|"]
    for tag, name, _ in HOSTS:
        for env, i in host_info.get(tag, {}).items():
            out.append(f"| {name} | {env} | " + ", ".join(f"{k} {v}" for k, v in sorted(i.get("versions", {}).items())) + " |")
    out.append("")
    for fam, ws in FAMILIES:
        out += [f"## {fam}", ""]
        for w in ws:
            out += [f"### {TITLES[w]}", ""]
            for tag, name, _ in HOSTS:
                rows = host_rows.get(tag)
                if not rows or not any(r["workload"] == w for r in rows):
                    continue
                out += [f"**{name}**", ""] + table(rows, w) + [""]
                fr = defaultdict(list)
                for r in rows:
                    if r["workload"] == w and r["first_s"] > 5 * r["median_s"] and r["first_s"] > 0.05:
                        fr[r["tool"] + (" GPU" if r["device"] == "gpu" else "")].append(r["first_s"])
                if fr:
                    out += ["First call (JIT compilation, tracing; excluded from the medians): " + "; ".join(
                        f"{t} {fmt_t(min(v))}" + (f"-{fmt_t(max(v))}" if len(v) > 1 else "") for t, v in sorted(fr.items())) + ".", ""]
                notes = sorted({f"{r['tool']}: {r['note']}" for r in rows if r["workload"] == w and r.get("note")})
                if notes:
                    out += ["Notes: " + "; ".join(notes) + ".", ""]
    out += ["## lightsim.quantum's GPU kernels against its own CPU (`lightsim quantum bench`)", "",
            "The Rust kernels called directly (no Python), double precision on both. This is not a comparison with another package.", ""]
    for tag, name, _ in HOSTS:
        p = RES / f"bench_{tag}.json"
        if not p.exists():
            continue
        b = json.loads(p.read_text())
        out += [f"**{name}**", "", "| kernel | size | CPU, 1 thread | CPU, all threads | GPU |", "|---|---|---|---|---|"]
        gpu = {r.get("n"): r.get("gpu_s") for r in b["rows"] if r.get("kernel") == "permanent" and "gpu_s" in r}
        for r in b["rows"]:
            if "cpu_threads_s" not in r:
                continue
            k = r["kernel"]
            if k == "permanent":
                out.append(f"| permanent | n = {r['n']} | {fmt_t(r.get('cpu_1thread_s'))} | {fmt_t(r['cpu_threads_s'])} ({r['threads']}) | {fmt_t(gpu.get(r['n']))} |")
            elif k == "slos":
                out.append(f"| SLOS probabilities | {r['photons']} photons / {r['modes']} modes | – | {fmt_t(r['cpu_threads_s'])} | {fmt_t(r.get('gpu_s'))} |")
        out.append("")
    out += ["## The density-matrix recurrence on the GPU (`lightsim quantum bench`)", "",
            "Value and gradient of a lossy heralded-state figure of merit (fidelity x sqrt(probability), 10 % loss) through the Bargmann recurrence of the density matrix: the box of `prod (cutoff^2)` amplitudes is filled level by level on the GPU, only the heralded block is copied back, and the backward pass visits that block only. CPU: the same computation on every core of the host. The first call also builds the box's level order on the host (cached for the following calls of an optimisation).", ""]
    for tag, name, _ in HOSTS:
        p = RES / f"bench_rec_{tag}.json"
        if not p.exists():
            continue
        b = json.loads(p.read_text())
        out += [f"**{name}**", "", "| modes | heralds | signal cutoff | amplitudes | CPU (all cores) | GPU | GPU speed-up | GPU first call |", "|---|---|---|---|---|---|---|---|"]
        for r in b["rows"]:
            if r.get("kernel") != "heralded_gradient":
                continue
            c, g = r.get("cpu_threads_s"), r.get("gpu_s")
            sp = f"{c / g:.0f}x" if c and g else "–"
            cpu_txt = fmt_t(c) if c else "beyond the CPU path's 2^28-amplitude limit"
            out.append(f"| {r['modes']} | {tuple(r['herald'])} | {r['signal_cutoff']} | {r['amplitudes']:,} | {cpu_txt} | {fmt_t(g)} | {sp} | {fmt_t(r.get('gpu_first_s'))} |")
        out.append("")
    sl = scaling_lines()
    if sl:
        out += ["## Parallel scaling of lightsim.quantum's CPU kernels", "",
                "Strong scaling: one problem, time against threads, each point in its own process pinned to the first cores of the list. Weak scaling: the problem grows by one size step per doubling of the threads. The kernels use rayon only (BLAS, OpenMP and numba pools at one thread).", ""] + sl
    cl = crossover_lines()
    if cl:
        out += ["## Where each hafnian algorithm is fastest", "",
                "The size thresholds of the automatic choice come from these measurements over several matrix structures (`benchmarks/quantum/crossover.py`).", ""] + cl
    gl2 = generality_lines()
    if gl2:
        out += ["## Generality: inputs the benchmark does not contain", "",
                "Every changed kernel timed before and after the speed work on other matrix structures, repeated-row patterns, displacements, cutoffs and mode counts (`benchmarks/quantum/generality.py`), same host, same threads.", ""] + gl2
    out += ["NOT_COMPARED", ""]
    notes = ROOT / "benchmarks" / "quantum" / "speed_notes.md"
    text = "\n".join(out)
    if notes.exists():
        parts = notes.read_text().split("\n## ")
        blocks = {p.split("\n", 1)[0].strip("# ").strip(): p.split("\n", 1)[1] if "\n" in p else "" for p in parts}
        gl = gpu_summary_lines(host_rows)
        text = text.replace("SUMMARY_NOTES", blocks.get("Summary notes", "").strip().replace("GPU_SUMMARY", "\n".join(gl) if gl else "GPU runs: see below."))
        text = text.replace("METHOD", blocks.get("Method", "").strip())
        text = text.replace("NOT_COMPARED", "## What was not compared, and why\n\n" + blocks.get("Not compared", "").strip())
    (ROOT / "docs" / "quantum" / "benchmarks.md").write_text(text.rstrip() + "\n")
    print("wrote docs/quantum/benchmarks.md")


if __name__ == "__main__":
    main()
