# Contributing to lightsim

## Repository layout

```text
lightsim/
├── crates/                  Rust workspace
│   ├── lightsim-core/       simulation description, grid, materials, rasterizer, plan compiler, CPU engine, drivers, results, gradients, validation cases
│   ├── lightsim-cuda/       GPU backend: device memory, kernel launches, multi-GPU slabs (loads the committed PTX)
│   ├── lightsim-wgpu/       portable GPU backend through wgpu: Vulkan and Metal (loads the committed SPIR-V)
│   ├── lightsim-fem/        finite elements: meshing, heat, electrostatics, modes
│   ├── lightsim-cli/        the `lightsim` command (run, bench, validate, rank, launch, gds, info)
│   └── lightsim-py/         Python extension module `lightsim._core` (PyO3)
├── kernels/                 GPU kernels in Rust, standalone crates built on their own (the PTX and SPIR-V are committed in the crates above)
│   ├── cuda/                compiled to PTX with cuda-oxide, one module per binary target: FDTD (src/main.rs), RF conformal metal and electro-optic statics (src/bin/)
│   └── spirv/               portable kernels, compiled to SPIR-V with rust-gpu (f64/: double-precision module, builder/)
├── python/
│   ├── lightsim/            Python package: simulation API, mode solvers, S-parameters, EME, circuits, inverse design, FEM front end, GUI
│   └── tests/               Python test suite (pytest), with its reference data in fixtures/
├── docs/                    documentation pages (built into the website), site.json, landing.json, figures in img/
├── examples/                runnable examples: gdsfactory MMI S-parameters, Mie sphere (3-D), Mie cylinder (2-D)
├── benchmarks/              the scripts and result files behind every measured number (see benchmarks/README.md)
│   ├── speed/               FDTD step throughput against FDTDX, multi-node, feature scenes, coupler, metalens
│   ├── gradients/           time per inverse-design gradient, engine gradients
│   ├── two_d/               2-D update throughput and 2.5-D applications
│   ├── invdes/              time per gradient against Meep, FDTDX, ceviche, fdtd-z
│   ├── gplugins/            gdsfactory plugin swap test against Meep
│   └── scaling/             research prototypes for devices too large for one simulation
├── scripts/                 developer tools: kernel build, docs check, API reference, multi-node launcher, sync, Enzyme tests, resource monitor of benchmark runs, the comparison page
└── .github/                 CI workflows (Rust checks, wheels, release) and their helper scripts
```

The version is set once, in `Cargo.toml` (see [RELEASING.md](RELEASING.md)).

## Checks

What CI runs (`.github/workflows/`), and what to run before a pull request:

```bash
cargo clippy --locked -p lightsim-core -p lightsim-fem -p lightsim-cli -p lightsim-py -p lightsim-wgpu --all-targets   # no warnings
cargo test --locked -p lightsim-core -p lightsim-fem                                                # CPU, validation cases included
maturin develop --release && pytest python/tests                                                     # Python suite on the CPU
python scripts/check_samples.py --no-run                                                             # docs lint, API reference fresh
```

The GPU checks need an NVIDIA GPU and are run by hand: `lightsim validate --device cuda:0`
(also with `LIGHTSIM_FUSED=0`, and on two GPUs with `--device cuda:0,1`),
`cargo test -p lightsim-cuda --release`, the Python suite with
`LIGHTSIM_DEVICE=cuda:0`, and `python scripts/check_samples.py` to run the
docs samples. [docs/validation.md](docs/validation.md) lists the physics cases.
The portable backend is checked the same way on any Vulkan or Metal GPU:
`lightsim validate --device vulkan:0` (or `metal:0`) with a build
`--features vulkan`, and the Python suite with `LIGHTSIM_DEVICE=vulkan:0`.

After a change to the public Python API, regenerate the reference with
`python scripts/gen_api.py`. After a change to `kernels/cuda/`, rebuild the PTX with
`scripts/build_kernels.sh` (needs the cuda-oxide toolchain); after a change to
`kernels/spirv/`, rebuild the SPIR-V with `scripts/build_spirv.sh` (needs the
nightly toolchain rust-gpu pins). Commit the rebuilt modules with the source
change: `kernels/tools/check_artifacts.sh [cuda|spirv]` rebuilds them into a
temporary folder and requires every committed module to be byte-identical
to the build (when a PTX module differs, it says whether only the function
order changed or which function bodies did). A refactor of kernel source
that should leave the kernels unchanged is checked with it before the
modules are regenerated.

## Environment variables of the tests and of kernel development

The switches a user may set are listed in
[docs/guide/cli.md](docs/guide/cli.md#environment-variables). These are for
the test suites and for kernel work only:

| variable | read by | effect |
|---|---|---|
| `LIGHTSIM_DEVICE` | Python tests, `lightsim-wgpu` tests | device of the tests that run on a device (`cpu` by default; `cuda:0`, `vulkan:0`, `metal:0`) |
| `LIGHTSIM_DEVICE2` | `lightsim-wgpu/tests/autodiff_portable.rs` | a second device of the same API, for the two-device checks |
| `LIGHTSIM_GPU` | `lightsim-cuda/tests/autodiff_gpu.rs`, `lightsim-eo/tests/grid3d_gpu.rs` | CUDA device ordinal (default 0) |
| `LIGHTSIM_SWEEP_DEVICES` | `python/tests/test_sweep_angle.py` | space-separated devices of the angle sweep |
| `LIGHTSIM_EIM_3D` | `python/tests/test_eim.py` | `1` also runs the 3-D reference (minutes on the CPU) |
| `LIGHTSIM_MODEL_TILE` | `lightsim-core/src/circuit.rs`, `python/tests/test_circuit_network.py` | tile of the circuit model evaluation (results do not depend on it) |
| `LIGHTSIM_PTX` | `lightsim-cuda` | path of a PTX file loaded instead of the built-in `lightsim_kernels.ptx` (try a rebuilt module without relinking) |
| `LIGHTSIM_SPV`, `LIGHTSIM_SPV_F64` | `lightsim-wgpu` | the same for the two SPIR-V modules |
| `LIGHTSIM_RF_BREAK` | `lightsim-core/src/rf/mod.rs`, `benchmarks/rf/` | brings back deliberately broken RF variants, to show that the validation cases catch them; read only by builds with the cargo feature `break-switches` (and by lightsim-core's own unit tests), never by a release build |

