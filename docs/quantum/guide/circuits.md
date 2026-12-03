# Circuits

A circuit is classical data: an S-matrix per frequency for every component,
composed into the transfer matrix `T(f) = S[outputs, inputs]` that acts on
the photons' creation operators (`a_out^dag = sum T a_in^dag`).

## Components

Built-ins are listed in [../reference/json-spec.md](../reference/json-spec.md)
(`lightsim quantum catalog` prints them). Conventions: `exp(-i omega t)`,
propagation `exp(+i beta L)`, couplers `[[t, ik], [ik, t]]`, powers for
`cross`, `kappa2`, `transmission`.

Measured or simulated devices enter as tables:

* lightsim: `lightsim.sparams.write_sparameters(component, ...)` returns
  `{"wavelengths", "o2@0,o1@0": array, ...}`; `lq.table_from_sparams(sp,
  inputs=[...], outputs=[...])` makes it a component (the inputs and outputs
  choose the forward direction and the mode order);
* files: `{"model": "file", "path": "dev.s4p"}` (Touchstone, RI/MA/DB, Hz to
  THz) or a JSON file in lightsim's naming;
* rings from resonance data: `lq.ring_from_resonance(f_res, Q_loaded, fsr,
  escape=...)` (high-finesse relations `kappa^2 = 2 pi f / (FSR Q_e)`,
  `1 - a^2 = 2 pi f / (FSR Q_i)`).

Tables are interpolated linearly in frequency (real and imaginary parts) and
clamped at the ends.

## Mode circuits and netlists

`lq.Circuit(n)` places components on numbered modes, one after another
(`bs`, `ps`, `loss`, `mzi`, `crossing`, `delay`, `waveguide`, `matrix`,
`add`, `circuit`, `unitary`). Only the forward block of each component is
used. `lq.Netlist()` connects ports (`instance`, `connect`, `port`) and is
solved exactly at each frequency, so reflections, resonances and feedback
loops are kept; its `inputs` / `outputs` define the modes.

## Loss and gain

A lossy `T` (singular values below 1) is dilated to a unitary on twice as
many modes, `[[T, sqrt(1 - T T^dag)], [sqrt(1 - T^dag T), -T^dag]]`; the extra
outputs are loss modes, traced out or summed over. A `T` with gain (a singular
value above 1, which numerical device data can show) is refused; use the
`no_loss` distributions (every photon detected, no dilation) for such data.

## Unitaries and meshes

`lq.clements(U)` returns the MZI angles of a rectangular mesh;
`lq.Circuit(n).unitary(U, coupler=component)` builds the mesh from real
couplers and phase shifters, so a simulated coupler (instead of an ideal
50:50 splitter) shows its effect on the implemented unitary.
