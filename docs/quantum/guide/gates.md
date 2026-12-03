# Encodings and gates

A gate is a circuit, a logical basis for inputs and outputs (dual-rail
qubits, or Fock states of one mode as in the nonlinear sign gate), ancilla
photons and herald patterns, each with a feed-forward correction. The
heralded map is computed exactly: loss modes and unmeasured modes are traced
out, herald detectors act as POVMs. `characterise` returns the Choi matrix,
the success probability (average and per input), the process fidelity, the
average gate fidelity and the Pauli transfer matrix; `apply` gives the output
of any logical input.

Built-ins, with their validated figures:

| gate | success | reference |
|---|---|---|
| post-selected CNOT | 1/9, fidelity 1 | Ralph, Langford, Bell, White, PRA 65, 062324 (2002) |
| nonlinear sign (KLM) | 1/4 for 0, 1, 2 photons, fidelity 1 | Knill, Laflamme, Milburn, Nature 409, 46 (2001) |
| type-I fusion | 1/2, fidelity 1 with the Z correction | Browne, Rudolph, PRL 95, 010501 (2005) |
| type-II fusion / Bell measurement | 1/2, no error | Browne and Rudolph; standard dual-rail BSM |
| GHZ-3 from two Bell pairs (type-I fusion) | 1/2, fidelity 1 | |

Replace the ideal couplers of a built-in by simulated ones (the
`coupler_third` / `coupler_half` arguments of the CNOT, `coupler` /
`crossing` of the fusion circuit) to see device imperfections, and add
detector models for efficiency and dark counts.
