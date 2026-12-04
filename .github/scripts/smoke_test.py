"""Smoke test of an installed lightsim wheel: import, devices, a tiny run.

    python smoke_test.py            # any build, on a machine without a GPU
    python smoke_test.py --gpu      # also run on cuda:0 and compare with the CPU

Without --gpu it checks that the machine has no NVIDIA GPU from lightsim's
point of view: devices() lists no CUDA device and device="cuda:0" raises an
error that says why. A build with the portable backend (Vulkan, Metal) may
list devices of a Vulkan or Metal driver: each listed one runs the tiny
simulation and agrees with the CPU; "vulkan:0" / "metal:0" without such a
device raise an error that says why. device="auto" runs on the CPU (the same
fields bit for bit) unless a portable GPU is listed.
"""

import argparse
import sys
import time

import numpy as np

import lightsim as ls
from lightsim.spec import um


def tiny_sim():
    f0 = ls.C0 / (1.0 * um)
    sim = ls.Simulation(min=[0, 0, 0], max=[2 * um, 1 * um, 1 * um], mesh=ls.UniformMesh(50e-9), run_time=30e-15)
    sim.add_source(ls.PointDipole([1 * um, 0.5 * um, 0.5 * um], "Ez", ls.GaussianPulse(f0, 0.3 * f0), name="dipole"))
    sim.add_monitor(ls.DFTMonitor("slice", [0, 0, 0.5 * um], [2 * um, 1 * um, 0.5 * um], [f0], components=("Ez",)))
    return sim


def run(device):
    t = time.perf_counter()
    res = tiny_sim().run(device=device)
    ez = res.field("slice", "Ez")
    print(f"  device={device!r}: backend {res.stats['backend']!r}, {res.stats['cells']} cells, {res.stats['steps']} steps, {time.perf_counter() - t:.2f} s")
    assert np.all(np.isfinite(ez)) and np.abs(ez).max() > 0
    return res, ez


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true", help="expect a GPU and run on cuda:0")
    args = ap.parse_args()

    print(f"lightsim {ls.__version__} ({ls.precision}) from {ls.__file__}")
    print(f"python {sys.version.split()[0]}, numpy {np.__version__}")
    devs = ls.devices()
    print(f"devices: {devs}")
    assert devs[0] == "cpu"
    assert ls.precision == "f32"

    print("runs:")
    _, ez_cpu = run("cpu")
    res_auto, ez_auto = run("auto")

    if args.gpu:
        assert any(d.startswith("cuda:0") for d in devs), "no GPU listed"
        assert res_auto.stats["backend"].lower().startswith("cuda") or "gpu" in res_auto.stats["backend"].lower(), res_auto.stats["backend"]
        _, ez_gpu = run("cuda:0")
        err = np.abs(ez_gpu - ez_cpu).max() / np.abs(ez_cpu).max()
        print(f"  max |Ez(cuda:0) - Ez(cpu)| / max |Ez(cpu)| = {err:.2e}")
        assert err < 1e-3, err
    else:
        assert not any(d.startswith("cuda") for d in devs), devs
        portable = [d.split()[0] for d in devs[1:] if d.startswith(("vulkan:", "metal:"))]
        assert len(portable) == len(devs) - 1, devs
        if res_auto.stats["backend"].startswith("cpu"):
            assert np.array_equal(ez_auto, ez_cpu)
        else:
            # a build with the portable backend on a machine with a Vulkan or Metal GPU
            assert portable and res_auto.stats["backend"].startswith(("vulkan:", "metal:")), (devs, res_auto.stats["backend"])
            assert np.abs(ez_auto - ez_cpu).max() < 1e-3 * np.abs(ez_cpu).max()
        for dev in portable:
            _, ez = run(dev)
            err = np.abs(ez - ez_cpu).max() / np.abs(ez_cpu).max()
            print(f"  max |Ez({dev}) - Ez(cpu)| / max |Ez(cpu)| = {err:.2e}")
            assert err < 1e-3, err
        expected = {
            "cuda:0": ("no NVIDIA GPU is available", "this lightsim build has no CUDA support"),
            "vulkan:0": ("vulkan:0 was requested, but this machine has 0 vulkan device(s)", "this lightsim build has no vulkan support"),
            "metal:0": ("metal:0 was requested, but this machine has 0 metal device(s)", "this lightsim build has no metal support"),
        }
        for dev, starts in expected.items():
            if dev in portable:
                continue
            try:
                tiny_sim().run(device=dev)
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                print(f"  device={dev!r} raised {type(e).__name__}: {msg}")
                assert msg.startswith(starts), msg
            else:
                raise AssertionError(f"device={dev!r} ran without such a device")
    quantum()
    command("lightsim", ls.__version__)
    print("smoke test passed")


def command(name, version):
    """The command the package installs: as `python -m NAME` and as the console script beside the interpreter."""
    import subprocess
    import sysconfig
    from pathlib import Path

    want = f"{name} {version}"
    out = subprocess.run([sys.executable, "-m", name, "--version"], capture_output=True, text=True, check=True).stdout.strip()
    assert out == want, out
    script = Path(sysconfig.get_path("scripts")) / (name + (".exe" if sys.platform == "win32" else ""))
    assert script.is_file(), f"no console script {script}"
    out = subprocess.run([str(script), "--version"], capture_output=True, text=True, check=True).stdout.strip()
    assert out == want, out
    print(f"command: {script} says {out!r}")


def quantum():
    """The quantum module is in the wheel: two photons on a balanced coupler
    leave together (Hong-Ou-Mandel), and the validation suite passes."""
    import lightsim.quantum as lq

    dist = lq.distribution(lq.Circuit(2).bs(0, 1, cross=0.5), [1, 1])
    assert set(dist) == {(2, 0), (0, 2)} and abs(dist[(2, 0)] - 0.5) < 1e-12, dist
    r = lq.validate()
    print(f"quantum: {r['passed']} validation cases passed, {r['failed']} failed (cuda kernels: {lq.has_cuda}, portable kernels: {lq.has_wgpu})")
    assert r["failed"] == 0 and r["passed"] > 100


if __name__ == "__main__":
    main()
