# From classical simulations to quantum light

lightsim's solvers compute the classical response of the devices (3-D FDTD
S-parameters, ring resonances by harmonic inversion, mode overlaps);
`lightsim.quantum` computes what quantum light does in them. The dependency
is one-way: `lightsim.quantum` reads matrices, from the solvers or from files.

`examples/quantum/lightsim/connections.py` works through three devices simulated with
lightsim (the data are the results of the q1, q2 and q3 examples of the lightsim
site, copied into `examples/quantum/lightsim/data`), and
`python/tests/quantum/test_lightsim_connections.py` checks that lightsim.quantum
reproduces the numbers the examples' own scripts computed:

| connection | lightsim data | quantity | example script | lightsim.quantum |
|---|---|---|---|---|
| HOM and fusion | 220 nm Si coupler and crossing, 1500-1600 nm | HOM visibility at 1550 nm | 0.99993230 | 0.99993230 (diff 2e-16) |
| | | worst HOM visibility over the band | 0.77808887 | 0.77808887 |
| | | type-II fusion success at 1550 nm | 0.47810998 | 0.47810998 |
| | | fusion error at 1550 nm | 4.2665e-4 | 4.2665e-4 |
| GBS | SiN ring resonances and coupler | mean photon numbers, click distribution, 256 click patterns | from `gbs.json` | max difference 1e-14 |
| | | ring OPO threshold power | 3.32243 W | 3.32243 W |
| quantum walk | 21-guide array mode overlaps | two-photon correlation similarity to coupled-mode theory | 0.971582 | 0.971582 |

What lightsim.quantum adds on the same data:

* HOM visibility of real photons through the coupler's frequency response:
  0.99993 for 0.8 nm wide photons, 0.99944 for 8 nm, 0.98757 for 40 nm.
* The raw simulated bar/cross phase (off 90 degrees by about 15 degrees at
  1550 nm) makes the symmetric coupler matrix non-passive (largest singular
  value 1.12): lightsim.quantum refuses it, which flags the discretisation
  artefact the q2 example corrects by hand.
* Fusion with threshold detectors of 90 % efficiency: success 0.387 (0.478 ideal).
* The q1 ring as a pulsed heralded source: purity 0.917 for a pump pulse
  0.1/kappa long, heralding efficiency 0.79 (the escape efficiency).
* The q3 walk with partially distinguishable photons (overlap 0.8): similarity
  0.948 and a bunching fraction 0.106 instead of 0.116.
* The q3 transfer matrix built from the FDTD overlaps has a largest singular
  value of 1.03 (numerical error), so its two-photon statistics are computed
  without a dilation (`no_loss`).

One difference to check in the q1 example: it maps the pump power to the
squeezing with `x = sqrt(P / P_th)`, the chi(2) form. For SFWM the parametric
gain is proportional to the intracavity pump power, so `x = P / P_th`
([../modules/sources.md](../modules/sources.md)); at the example's 0.5 W and
`P_th = 3.32 W` this gives 1.96 dB of squeezing (r = 0.303) instead of 4.47 dB
(r = 0.819).

## Devices simulated with lightsim as components

A resonance found by harmonic inversion (`lightsim.resonance.harminv`, an
object with `freq` and `Q`) becomes an all-pass ring:

```python
from types import SimpleNamespace

from lightsim.quantum.lightsim_bridge import ring_component

resonance = SimpleNamespace(freq=193.4e12, Q=2.0e5)     # as returned by lightsim.resonance.harminv
ring = ring_component(resonance, fsr=200e9, escape=0.8)
print(ring["model"])
```

A gdsfactory component becomes a table component through a 3-D FDTD run
(`lightsim.sparams.write_sparameters`), and three resonances a
four-wave-mixing source:

```text
coupler = sparams_component(gf_coupler, inputs=["o1", "o2"], outputs=["o4", "o3"], wavelengths=wl)
source = ring_sfwm(idler, pump, signal, escapes=(0.8, 0.8, 0.8), length=L, ng=ng, gamma=gamma)
```
