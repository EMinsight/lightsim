# Command line

```text
lightsim quantum run SPEC.json [-o OUT.json] [--stream]
lightsim quantum validate [--filter TEXT] [--json OUT.json] [--gpu [DEVICE]] [--precision f64|ds] [--gpu-only]
lightsim quantum bench [--json OUT.json] [--gpu [DEVICE]] [--precision f64|ds] [--quick] [--only permanent,hafnian,distribution,threshold]
lightsim quantum info
lightsim quantum catalog
```

`run` executes a JSON document ([../reference/json-spec.md](../reference/json-spec.md)).
Progress goes to stderr as JSON lines; `--stream` sends progress and the final
result to stdout as JSON lines (for a GUI reading a pipe). `validate` runs the
analytic validation suite (exit status 1 on any failure); `bench` times the
kernels; `info` lists threads and GPUs; `catalog` prints the built-in
components.

`--gpu DEVICE` adds the GPU cases (validate) or the GPU kernels (bench):
`N` or `cuda:N` is a CUDA device (feature `cuda`), `vulkan:N` or `metal:N` a
device of the portable backend (feature `wgpu`). A bare `--gpu` is CUDA
device 0 in a CUDA build, else the first portable GPU; in a build without
CUDA `--gpu N` is the n-th portable GPU. `--precision` (or a suffix,
`vulkan:0:ds`) picks the portable backend's arithmetic: `f64` on devices
with double precision (the default there), `ds` (double-single) anywhere
(the only choice on Metal). See [gpu.md](gpu.md).
