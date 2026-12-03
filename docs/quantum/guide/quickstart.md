# Quick start

## Hong-Ou-Mandel interference in three ways

Python:

```python
import lightsim.quantum as lq

c = lq.Circuit(2).bs(0, 1, cross=0.5)
print(lq.distribution(c, [1, 1]))         # {(2, 0): 0.5, (0, 2): 0.5}: no coincidences

# two Gaussian photons, 50 GHz rms bandwidth, 2 ps apart
r = lq.hom(c, {"mode": 0, "shape": "gaussian", "sigma": 50e9},
              {"mode": 1, "shape": "gaussian", "sigma": 50e9, "delay": 2e-12},
              grid={"span": 1e12, "points": 241})
print(r["coincidence"], r["visibility"])
```

JSON and the CLI:

```json
{"circuit": {"kind": "modes", "modes": 2,
             "elements": [{"modes": [0, 1], "model": "beam_splitter", "cross": 0.5}]},
 "wavelength": 1.55e-6,
 "tasks": [{"type": "distribution", "input": [1, 1]}]}
```

```bash
lightsim quantum run hom.json
```

Rust:

```rust
use lightsim_quantum::{circuit::ModeCircuit, fock};
let mut c = ModeCircuit::new(2);
c.bs(0, 1, 0.5);
let u = c.transfer(1.934e14)?;
let d = fock::distribution(&u, &[1, 1], 1e-12)?;
```

## A gate with a simulated coupler

S-parameters in the form `lightsim.sparams.write_sparameters` returns them
become a component. Here they are those of an ideal 50:50 coupler; a
simulated coupler has the same keys:

```python
import numpy as np
import lightsim.quantum as lq

t = np.sqrt(0.5)
sp = {"wavelengths": np.array([1.54e-6, 1.55e-6, 1.56e-6]),
      "o4@0,o1@0": np.full(3, t + 0j), "o3@0,o2@0": np.full(3, t + 0j),
      "o3@0,o1@0": np.full(3, 1j * t), "o4@0,o2@0": np.full(3, 1j * t)}
coupler = lq.table_from_sparams(sp, inputs=["o1", "o2"], outputs=["o4", "o3"])
cnot = lq.gate("cnot_postselected")     # ideal: success 1/9, fidelity 1
print(coupler["ports"], round(cnot["success_probability"], 4))
```

## Gaussian boson sampling

```python
rng = np.random.default_rng(1)
U = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]   # a random 4-mode interferometer
doc = {"circuit": lq.Circuit(4).unitary(U),
       "tasks": [{"type": "gaussian",
                  "state": [{"op": "squeeze", "mode": k, "r": 0.6} for k in range(4)] + [{"op": "circuit"}],
                  "threshold": "all", "detector_efficiency": 0.9}]}
res = lq.run(doc)["results"][0]
res["click_numbers"]
```

See [circuits.md](circuits.md), [photons.md](photons.md),
[gaussian.md](gaussian.md), [sources.md](sources.md), [gates.md](gates.md)
and the format reference [../reference/json-spec.md](../reference/json-spec.md).
