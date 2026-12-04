# Changelog

## 0.1.1

- A device name of the portable backend (`vulkan:0`, `metal:0`) means the
  same GPU for as long as the program runs: the driver is asked for its
  devices once. 0.1.0 asked at every call. On an NVIDIA GB10 (arm64 Linux,
  driver 580) the Vulkan driver stops reporting the GPU after about a dozen
  such requests in one process, and `vulkan:0` then named the next device,
  the software one. `cuda:0` and `device="auto"`, which takes CUDA on that
  machine, were not affected.
- Tests: on a GPU without double precision (Apple's, through Metal) the two
  gain-medium tests check that the run is refused with that reason, instead
  of failing.

## 0.1.0

The first release on PyPI: the FDTD engine on CPUs, on NVIDIA GPUs through
CUDA and on AMD, Intel, NVIDIA and Apple GPUs through Vulkan and Metal; mode
solvers, eigenmode expansion, finite elements, circuits, inverse design,
process design kits, fabrication Monte Carlo; quantum light
(`lightsim.quantum`); the Python package with the `lightsim` command.
