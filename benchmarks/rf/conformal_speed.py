"""Cost of conformal metal on the GPU: a PEC sphere (radius n/5 cells) under
a plane wave in an n^3 box with PML, staircased against conformal, the same
number of steps; reports the time per step and the cells per second.

    python benchmarks/rf/conformal_speed.py --device cuda:0 [--n 384] [--steps 2000] [--repeat 3] [--out f.json]
"""
import argparse, json, os, time
import lightsim as ls
from lightsim import rf


def scene(n, steps, conformal):
    h = 1e-3
    l = n * h / 2
    sim = ls.Simulation(min=[-l] * 3, max=[l] * 3, mesh=ls.UniformMesh(h), run_time=1.0)
    sim.add_structure(ls.Sphere([0.31 * h, -0.23 * h, 0.17 * h], n * h / 5), rf.Metal("m", conformal=conformal))
    t = 0.3 * n * h
    sim.add_source(ls.TFSF([-t] * 3, [t] * 3, 0, "+", "Ez", ls.GaussianPulse(10e9, 5e9), name="pw"))
    sim.shutoff = None
    dt, _ = sim.time_info()
    sim.run_time = steps * dt
    return sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n", type=int, default=384)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = []
    for rep in range(a.repeat):
        order = (False, True) if rep % 2 == 0 else (True, False)
        for conf in order:
            sim = scene(a.n, a.steps, conf)
            t = time.time()
            r = sim.run(device=a.device)
            wall = time.time() - t
            st = r.stats
            row = {"conformal": conf, "rep": rep, "n": a.n, "steps": st["steps"], "seconds": st["seconds"], "wall": wall, "mcells_per_s": st.get("mcells_per_s"),
                   "device": a.device, "backend": st["backend"], "fused_env": os.environ.get("LIGHTSIM_FUSED", "")}
            rows.append(row)
            print(f"rep {rep} conformal={conf!s:5} {st['steps']} steps {st['seconds']:.3f} s ({st.get('mcells_per_s', 0):.0f} Mcells/s) {st['backend']}", flush=True)
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
