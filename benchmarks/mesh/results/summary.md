
## copper_cylinder

reference: 1.1473899e+10

| mesh | setting | cells | smallest step (m) | time step (s) | run (s) | error | estimate |
|---|---|---|---|---|---|---|---|
| uniform | 0.001 | 2704 | 1.000e-03 | 9.629e-13 | 0.39 | 1.80e-03 |  |
| uniform | 0.0005 | 21632 | 5.000e-04 | 4.815e-13 | 0.54 | 6.45e-04 |  |
| uniform | 0.00025 | 173056 | 2.500e-04 | 2.407e-13 | 1.13 | 3.32e-04 |  |
| geometry | 10 | 1156 | 9.472e-04 | 9.398e-13 | 0.27 | 5.48e-03 |  |
| geometry | 14 | 1600 | 8.668e-04 | 8.889e-13 | 0.28 | 3.15e-03 |  |
| geometry | 20 | 2400 | 8.608e-04 | 8.958e-13 | 0.28 | 2.11e-03 |  |
| geometry | 28 | 6936 | 6.595e-04 | 6.482e-13 | 0.40 | 1.22e-03 |  |
| geometry | 40 | 19208 | 4.385e-04 | 4.479e-13 | 0.59 | 5.74e-04 |  |
| geometry | 56 | 46240 | 3.295e-04 | 3.422e-13 | 0.78 | 4.09e-04 |  |
| adaptive_restriction | 0 | 1156 | 9.472e-04 | 9.398e-13 | 0.27 | 5.48e-03 |  |
| adaptive_restriction | 1 | 1596 | 9.407e-04 | 9.433e-13 | 0.26 | 2.48e-03 | 7.90e-03 |
| adaptive_restriction | 2 | 2200 | 9.392e-04 | 9.258e-13 | 0.28 | 3.42e-03 | 2.49e-03 |
| adaptive_restriction | 3 | 2916 | 8.715e-04 | 8.895e-13 | 0.28 | 1.49e-03 | 5.95e-03 |
| adaptive_restriction | 4 | 4216 | 4.522e-04 | 5.285e-13 | 0.48 | 1.21e-03 | 6.19e-04 |
| adaptive_restriction | 5 | 7568 | 4.489e-04 | 5.122e-13 | 0.49 | 4.18e-04 | 9.96e-04 |
| adaptive_restriction | 6 | 9800 | 4.666e-04 | 5.353e-13 | 0.48 | 2.71e-04 | 5.00e-04 |
| adaptive_restriction | 7 | 14160 | 2.544e-04 | 3.047e-13 | 0.81 | 2.03e-04 | 1.52e-04 |
| adaptive_restriction | 8 | 18176 | 2.475e-04 | 2.924e-13 | 0.85 | 3.25e-05 | 6.01e-04 |
| adaptive_restriction | 9 | 23360 | 2.478e-04 | 2.917e-13 | 0.87 | 1.67e-05 | 1.72e-04 |
| adaptive_jump | 0 | 1156 | 9.472e-04 | 9.398e-13 | 0.27 | 5.48e-03 |  |
| adaptive_jump | 1 | 2112 | 9.317e-04 | 9.291e-13 | 0.27 | 3.13e-03 | 2.85e-03 |
| adaptive_jump | 2 | 2704 | 8.796e-04 | 8.930e-13 | 0.29 | 1.48e-03 | 5.90e-03 |
| adaptive_jump | 3 | 5472 | 5.024e-04 | 5.657e-13 | 0.45 | 7.13e-04 | 7.68e-04 |
| adaptive_jump | 4 | 7896 | 4.810e-04 | 5.448e-13 | 0.47 | 6.12e-04 | 2.28e-04 |
| adaptive_jump | 5 | 10000 | 4.592e-04 | 5.239e-13 | 0.49 | 6.51e-04 | 1.45e-04 |
| adaptive_jump | 6 | 14400 | 2.520e-04 | 2.982e-13 | 0.86 | 4.32e-04 | 4.97e-04 |
| adaptive_jump | 7 | 21024 | 2.537e-04 | 2.999e-13 | 0.85 | 1.25e-04 | 6.68e-04 |
| adaptive_jump | 8 | 29520 | 2.308e-04 | 2.840e-13 | 0.90 | 2.39e-04 | 2.81e-04 |
| adaptive_jump | 9 | 38352 | 2.293e-04 | 2.715e-13 | 0.95 | 1.55e-04 | 2.81e-04 |
cells for error 0.01: | uniform 2704 | geometry 1156 | adaptive_restriction 1156 | adaptive_jump 1156
cells for error 0.003: | uniform 2704 | geometry 1683 | adaptive_restriction 1596 | adaptive_jump 2704
cells for error 0.001: | uniform 8914 | geometry 9077 | adaptive_restriction 7568 | adaptive_jump 5472
cells for error 0.0003: | uniform - | geometry - | adaptive_restriction 9800 | adaptive_jump 21024
adaptive_restriction: the estimate bracketed the true error in 6 of 9 passes
adaptive_restriction: last pass 9: 23360 cells, error 1.67e-05, estimate 1.72e-04 (brackets); pass limit
adaptive_jump: the estimate bracketed the true error in 6 of 9 passes
adaptive_jump: last pass 9: 38352 cells, error 1.55e-04, estimate 2.81e-04 (brackets); pass limit

## grating

reference: -1.290577e-38, -1.3684623e-38, -1.3869999e-38, -1.3580702e-38, -1.2937989e-38

| mesh | setting | cells | smallest step (m) | time step (s) | run (s) | error | estimate |
|---|---|---|---|---|---|---|---|
| geometry | 10 | 448 | 3.589e-08 | 8.985e-17 | 0.06 | 5.99e-02 |  |
| geometry | 14 | 774 | 2.802e-08 | 6.741e-17 | 0.08 | 2.73e-02 |  |
| geometry | 20 | 1440 | 1.991e-08 | 4.734e-17 | 0.11 | 1.40e-02 |  |
| geometry | 28 | 2592 | 1.465e-08 | 3.433e-17 | 0.15 | 6.99e-03 |  |
| geometry | 40 | 4972 | 1.043e-08 | 2.435e-17 | 0.22 | 3.56e-03 |  |
| uniform | 4e-08 | 1200 | 3.875e-08 | 9.191e-17 | 0.11 | 7.27e-03 |  |
| uniform | 2.8e-08 | 2354 | 2.804e-08 | 6.564e-17 | 0.16 | 3.36e-03 |  |
| uniform | 2e-08 | 4650 | 2.000e-08 | 4.670e-17 | 0.21 | 2.89e-03 |  |
| uniform | 1.4e-08 | 9416 | 1.402e-08 | 3.282e-17 | 0.30 | 6.46e-04 |  |
| auto | 10 | 462 | 4.171e-08 | 9.741e-17 | 0.10 | 4.77e-02 |  |
| auto | 14 | 792 | 2.980e-08 | 6.958e-17 | 0.15 | 2.61e-02 |  |
| auto | 20 | 1464 | 2.086e-08 | 4.870e-17 | 0.22 | 1.17e-02 |  |
| auto | 28 | 2688 | 1.490e-08 | 3.479e-17 | 0.31 | 6.14e-03 |  |
| auto | 40 | 5474 | 1.043e-08 | 2.435e-17 | 0.42 | 2.84e-03 |  |
| adaptive_restriction | 0 | 448 | 3.589e-08 | 8.985e-17 | 0.20 | 5.99e-02 |  |
| adaptive_restriction | 1 | 644 | 3.589e-08 | 8.985e-17 | 0.08 | 1.85e-02 | 4.22e-02 |
| adaptive_restriction | 2 | 810 | 3.451e-08 | 8.710e-17 | 0.07 | 8.34e-03 | 4.53e-02 |
| adaptive_restriction | 3 | 1040 | 3.419e-08 | 8.663e-17 | 0.08 | 3.61e-03 | 1.67e-02 |
| adaptive_restriction | 4 | 2494 | 1.686e-08 | 4.253e-17 | 0.16 | 2.90e-03 | 2.66e-02 |
| adaptive_restriction | 5 | 3306 | 1.686e-08 | 4.226e-17 | 0.15 | 3.56e-03 | 1.10e-03 |
| adaptive_restriction | 6 (check) | 6930 | 1.090e-08 | 2.781e-17 | 0.23 | 2.84e-03 | 1.43e-03 |
| adaptive_jump | 0 | 448 | 3.589e-08 | 8.985e-17 | 0.07 | 5.99e-02 |  |
| adaptive_jump | 1 | 588 | 3.589e-08 | 8.985e-17 | 0.08 | 1.65e-02 | 6.11e-02 |
| adaptive_jump | 2 | 854 | 3.589e-08 | 8.920e-17 | 0.07 | 4.18e-03 | 1.52e-02 |
| adaptive_jump | 3 | 1072 | 3.426e-08 | 8.683e-17 | 0.08 | 3.51e-03 | 3.01e-03 |
| adaptive_jump | 4 | 1620 | 1.739e-08 | 4.314e-17 | 0.15 | 3.73e-03 | 6.66e-03 |
| adaptive_jump | 5 | 2825 | 1.886e-08 | 4.509e-17 | 0.16 | 3.29e-03 | 6.88e-04 |
| adaptive_jump | 6 (check) | 5478 | 1.224e-08 | 2.960e-17 | 0.22 | 2.72e-03 | 1.14e-03 |
cells for error 0.01: | geometry 1912 | uniform 1200 | auto 1699 | adaptive_restriction 810 | adaptive_jump 854
cells for error 0.003: | geometry - | uniform 3951 | auto 5212 | adaptive_restriction 2494 | adaptive_jump 5478
cells for error 0.001: | geometry - | uniform 7666 | auto - | adaptive_restriction - | adaptive_jump -
cells for error 0.0003: | geometry - | uniform - | auto - | adaptive_restriction - | adaptive_jump -
adaptive_restriction: the estimate bracketed the true error in 4 of 6 passes
adaptive_restriction: last pass 6 (check): 6930 cells, error 2.84e-03, estimate 1.43e-03 (does not bracket); estimated error 1.43e-3 < tolerance 2.00e-3 (check pass, change 7.16e-4)
adaptive_jump: the estimate bracketed the true error in 3 of 6 passes
adaptive_jump: last pass 6 (check): 5478 cells, error 2.72e-03, estimate 1.14e-03 (does not bracket); estimated error 1.14e-3 < tolerance 2.00e-3 (check pass, change 5.71e-4)

## patch

reference: 2.3629849e+09

| mesh | setting | cells | smallest step (m) | time step (s) | run (s) | error | estimate |
|---|---|---|---|---|---|---|---|
| geometry | 10 | 12000 | 8.228e-05 | 2.715e-13 | 1.55 | 3.27e-04 |  |
| geometry | 14 | 26656 | 5.959e-05 | 1.967e-13 | 2.09 | 1.28e-02 |  |
| geometry | 20 | 61180 | 3.991e-05 | 1.316e-13 | 3.17 | 1.85e-02 |  |
| geometry | 28 | 119392 | 2.877e-05 | 9.496e-14 | 4.41 | 7.19e-03 |  |
| adaptive_restriction | 0 | 12000 | 8.228e-05 | 2.715e-13 | 1.53 | 3.27e-04 |  |
| adaptive_restriction | 1 | 18900 | 8.295e-05 | 2.737e-13 | 1.53 | 4.69e-03 | 1.41e-02 |
| adaptive_restriction | 2 | 24381 | 8.389e-05 | 2.768e-13 | 1.47 | 6.07e-03 | 7.38e-03 |
| adaptive_restriction | 3 | 40248 | 8.389e-05 | 2.760e-13 | 1.52 | 9.99e-03 | 5.97e-03 |
| adaptive_restriction | 4 | 52288 | 8.389e-05 | 2.760e-13 | 1.51 | 1.92e-02 | 3.03e-02 |
| adaptive_restriction | 5 | 72756 | 8.389e-05 | 2.759e-13 | 1.50 | 2.06e-02 | 3.54e-03 |
| adaptive_restriction | 6 | 117000 | 8.758e-05 | 2.879e-13 | 1.52 | 2.11e-02 | 1.11e-03 |
| adaptive_restriction | 7 (check) | 305235 | 5.591e-05 | 1.839e-13 | 2.67 | 2.20e-02 | 1.82e-03 |
| adaptive_jump | 0 | 12000 | 8.228e-05 | 2.715e-13 | 1.53 | 3.27e-04 |  |
| adaptive_jump | 1 | 15708 | 8.227e-05 | 2.715e-13 | 1.52 | 3.45e-03 | 1.92e-02 |
| adaptive_jump | 2 | 19950 | 8.409e-05 | 2.775e-13 | 1.52 | 5.17e-03 | 9.87e-03 |
| adaptive_jump | 3 | 27993 | 8.409e-05 | 2.773e-13 | 1.45 | 5.83e-03 | 2.63e-03 |
| adaptive_jump | 4 | 35217 | 8.409e-05 | 2.772e-13 | 1.45 | 6.82e-03 | 3.78e-03 |
| adaptive_jump | 5 | 45150 | 8.409e-05 | 2.772e-13 | 1.56 | 6.92e-03 | 5.69e-04 |
| adaptive_jump | 6 (check) | 128340 | 5.662e-05 | 1.866e-13 | 2.37 | 1.69e-02 | 1.96e-02 |
| adaptive_jump | 7 | 175560 | 5.986e-05 | 1.973e-13 | 2.33 | 1.79e-02 | 4.08e-03 |
cells for error 0.01: | geometry 94577 | adaptive_restriction 12000 | adaptive_jump 12000
cells for error 0.003: | geometry 12000 | adaptive_restriction 12000 | adaptive_jump 12000
cells for error 0.001: | geometry 12000 | adaptive_restriction 12000 | adaptive_jump 12000
cells for error 0.0003: | geometry - | adaptive_restriction - | adaptive_jump -
adaptive_restriction: the estimate bracketed the true error in 3 of 7 passes
adaptive_restriction: last pass 7 (check): 305235 cells, error 2.20e-02, estimate 1.82e-03 (does not bracket); estimated error 1.82e-3 < tolerance 2.00e-3 (check pass, change 9.08e-4)
adaptive_jump: the estimate bracketed the true error in 3 of 7 passes
adaptive_jump: last pass 7: 175560 cells, error 1.79e-02, estimate 4.08e-03 (does not bracket); pass limit

## rf_patch

reference: 2.4606214e+09

| mesh | setting | cells | smallest step (m) | time step (s) | run (s) | error | estimate |
|---|---|---|---|---|---|---|---|
| geometry | 10 | 30940 | 5.080e-04 | 1.635e-12 | 0.48 | 1.07e-02 |  |
| geometry | 14 | 52022 | 5.080e-04 | 1.637e-12 | 0.32 | 1.63e-02 |  |
| geometry | 20 | 116688 | 5.080e-04 | 1.614e-12 | 0.35 | 6.61e-03 |  |
| geometry | 28 | 279300 | 3.810e-04 | 1.211e-12 | 0.48 | 2.45e-03 |  |
| geometry | 40 | 707712 | 2.540e-04 | 8.107e-13 | 0.87 | 3.98e-04 |  |
| geometry_fc3 | 56 | 1508304 | 5.080e-04 | 1.348e-12 | 1.47 | 2.03e-03 |  |
| geometry_fc3 | 80 | 4328140 | 5.080e-04 | 1.140e-12 | 3.70 | 2.46e-03 |  |
| uniform | 0.002 | 1980000 | 7.620e-04 | 2.215e-12 | 1.22 | 4.32e-02 |  |
| uniform | 0.001 | 15840000 | 3.810e-04 | 1.108e-12 | 9.88 | 2.07e-02 |  |
| uniform | 0.0005 | 126720000 | 1.905e-04 | 5.538e-13 | 142.28 | 1.05e-02 |  |
| adaptive_restriction | 0 | 30940 | 5.080e-04 | 1.635e-12 | 0.47 | 1.07e-02 |  |
| adaptive_restriction | 1 | 45240 | 5.080e-04 | 1.628e-12 | 0.33 | 7.36e-03 | 6.19e-02 |
| adaptive_restriction | 2 | 62400 | 5.080e-04 | 1.492e-12 | 0.36 | 5.77e-03 | 4.24e-03 |
| adaptive_restriction | 3 | 83655 | 5.080e-04 | 1.492e-12 | 0.38 | 3.91e-03 | 5.47e-03 |
| adaptive_restriction | 4 | 114342 | 5.080e-04 | 1.487e-12 | 0.38 | 2.45e-03 | 6.33e-03 |
| adaptive_restriction | 5 | 164724 | 5.080e-04 | 1.480e-12 | 0.37 | 2.27e-03 | 6.55e-04 |
| adaptive_restriction | 6 (check) | 457425 | 3.405e-04 | 9.928e-13 | 0.68 | 1.71e-03 | 1.12e-03 |
| adaptive_jump | 0 | 30940 | 5.080e-04 | 1.635e-12 | 0.32 | 1.07e-02 |  |
| adaptive_jump | 1 | 48488 | 5.080e-04 | 1.628e-12 | 0.36 | 7.62e-03 | 5.18e-02 |
| adaptive_jump | 2 | 73440 | 5.042e-04 | 1.616e-12 | 0.32 | 6.34e-03 | 4.03e-03 |
| adaptive_jump | 3 | 152766 | 5.009e-04 | 1.601e-12 | 0.35 | 6.21e-03 | 2.20e-04 |
| adaptive_jump | 4 (check) | 434304 | 3.380e-04 | 1.083e-12 | 0.59 | 2.44e-03 | 7.55e-03 |
| adaptive_jump | 5 | 567567 | 3.046e-04 | 9.807e-13 | 0.69 | 2.25e-03 | 9.82e-04 |
| adaptive_jump | 6 (check) | 1850828 | 2.176e-04 | 6.983e-13 | 3.21 | 8.50e-04 | 2.80e-03 |
| adaptive_jump | 7 | 2677752 | 2.176e-04 | 6.967e-13 | 3.95 | 7.60e-04 | 3.23e-04 |
cells for error 0.01: | geometry 80620 | geometry_fc3 1508304 | uniform - | adaptive_restriction 45240 | adaptive_jump 48488
cells for error 0.003: | geometry 233396 | geometry_fc3 1508304 | uniform - | adaptive_restriction 114342 | adaptive_jump 434304
cells for error 0.001: | geometry 441552 | geometry_fc3 - | uniform - | adaptive_restriction - | adaptive_jump 1850828
cells for error 0.0003: | geometry - | geometry_fc3 - | uniform - | adaptive_restriction - | adaptive_jump -
adaptive_restriction: the estimate bracketed the true error in 3 of 6 passes
adaptive_restriction: last pass 6 (check): 457425 cells, error 1.71e-03, estimate 1.12e-03 (does not bracket); estimated error 1.12e-3 < tolerance 2.00e-3 (check pass, change 5.58e-4)
adaptive_jump: the estimate bracketed the true error in 3 of 7 passes
adaptive_jump: last pass 7: 2677752 cells, error 7.60e-04, estimate 3.23e-04 (does not bracket); estimated error 3.23e-4 < tolerance 2.00e-3 from the change between passes; the check pass is beyond the pass limit

## ring

reference: 1.9476875e+14

| mesh | setting | cells | smallest step (m) | time step (s) | run (s) | error | estimate |
|---|---|---|---|---|---|---|---|
| geometry | 10 | 8100 | 4.895e-08 | 1.143e-16 | 0.07 | 9.93e-03 |  |
| geometry | 14 | 15876 | 3.470e-08 | 8.103e-17 | 0.10 | 4.50e-03 |  |
| geometry | 20 | 30976 | 2.465e-08 | 5.757e-17 | 0.14 | 1.96e-03 |  |
| geometry | 28 | 60516 | 1.759e-08 | 4.107e-17 | 0.19 | 7.91e-04 |  |
| geometry | 40 | 122500 | 1.232e-08 | 2.876e-17 | 0.29 | 2.76e-04 |  |
| uniform | 4e-08 | 18496 | 4.007e-08 | 9.357e-17 | 0.12 | 6.09e-03 |  |
| uniform | 2.8e-08 | 38025 | 2.795e-08 | 6.526e-17 | 0.17 | 2.65e-03 |  |
| uniform | 2e-08 | 74529 | 1.996e-08 | 4.662e-17 | 0.32 | 1.04e-03 |  |
| uniform | 1.4e-08 | 151321 | 1.401e-08 | 3.271e-17 | 0.59 | 4.06e-04 |  |
| auto | 10 | 10000 | 4.459e-08 | 1.041e-16 | 0.11 | 7.91e-03 |  |
| auto | 14 | 19044 | 3.185e-08 | 7.437e-17 | 0.15 | 3.74e-03 |  |
| auto | 20 | 38416 | 2.230e-08 | 5.206e-17 | 0.21 | 1.55e-03 |  |
| auto | 28 | 73984 | 1.593e-08 | 3.719e-17 | 0.40 | 6.15e-04 |  |
| auto | 40 | 150544 | 1.115e-08 | 2.603e-17 | 0.72 | 1.63e-04 |  |
| adaptive_restriction | 0 | 8100 | 4.895e-08 | 1.143e-16 | 0.19 | 9.93e-03 |  |
| adaptive_restriction | 1 | 11526 | 4.459e-08 | 1.092e-16 | 0.08 | 9.12e-03 | 1.93e-03 |
| adaptive_restriction | 2 | 19096 | 2.460e-08 | 5.747e-17 | 0.15 | 4.11e-03 | 7.67e-03 |
| adaptive_restriction | 3 | 24178 | 2.450e-08 | 5.998e-17 | 0.15 | 2.18e-03 | 7.27e-03 |
| adaptive_restriction | 4 | 41580 | 1.365e-08 | 3.329e-17 | 0.25 | 7.63e-04 | 3.85e-03 |
| adaptive_restriction | 5 | 58082 | 1.238e-08 | 3.147e-17 | 0.27 | 6.24e-05 | 1.77e-03 |
| adaptive_restriction | 6 | 79475 | 1.237e-08 | 3.016e-17 | 0.29 | 2.85e-04 | 6.03e-04 |
| adaptive_restriction | 7 | 141642 | 6.841e-09 | 1.667e-17 | 0.54 | 5.69e-05 | 4.36e-04 |
| adaptive_restriction | 8 | 184884 | 6.832e-09 | 1.666e-17 | 0.59 | 1.57e-04 | 3.27e-04 |
| adaptive_restriction | 9 | 233500 | 6.833e-09 | 1.665e-17 | 0.73 | 3.72e-05 | 7.38e-04 |
| adaptive_jump | 0 | 8100 | 4.895e-08 | 1.143e-16 | 0.07 | 9.93e-03 |  |
| adaptive_jump | 1 | 11074 | 4.459e-08 | 1.088e-16 | 0.08 | 9.17e-03 | 2.09e-03 |
| adaptive_jump | 2 | 13924 | 4.470e-08 | 1.044e-16 | 0.08 | 7.93e-03 | 4.88e-03 |
| adaptive_jump | 3 | 20880 | 2.464e-08 | 5.760e-17 | 0.13 | 3.08e-03 | 9.73e-03 |
| adaptive_jump | 4 | 29756 | 2.237e-08 | 5.231e-17 | 0.14 | 1.73e-03 | 3.19e-03 |
| adaptive_jump | 5 | 54120 | 1.140e-08 | 2.768e-17 | 0.30 | 1.23e-03 | 6.12e-04 |
| adaptive_jump | 6 | 96084 | 1.123e-08 | 2.640e-17 | 0.33 | 1.59e-04 | 1.38e-03 |
| adaptive_jump | 7 | 167700 | 6.419e-09 | 1.546e-17 | 0.59 | 1.85e-04 | 3.49e-05 |
| adaptive_jump | 8 (check) | 362520 | 4.282e-09 | 1.031e-17 | 1.32 | 4.11e-05 | 2.88e-04 |
| adaptive_jump | 9 | 589680 | 3.872e-09 | 9.324e-18 | 2.01 | 2.28e-06 | 6.93e-05 |
cells for error 0.01: | geometry 8100 | uniform 18496 | auto 10000 | adaptive_restriction 8100 | adaptive_jump 8100
cells for error 0.003: | geometry 22005 | uniform 34120 | auto 22717 | adaptive_restriction 24178 | adaptive_jump 29756
cells for error 0.001: | geometry 50917 | uniform 76536 | auto 52483 | adaptive_restriction 41580 | adaptive_jump 96084
cells for error 0.0003: | geometry 115972 | uniform - | auto 108601 | adaptive_restriction 58082 | adaptive_jump 96084
adaptive_restriction: the estimate bracketed the true error in 8 of 9 passes
adaptive_restriction: last pass 9: 233500 cells, error 3.72e-05, estimate 7.38e-04 (brackets); pass limit
adaptive_jump: the estimate bracketed the true error in 5 of 9 passes
adaptive_jump: last pass 9: 589680 cells, error 2.28e-06, estimate 6.93e-05 (brackets); estimated error 6.93e-5 < tolerance 1.00e-4 from the change between passes; the check pass is beyond the pass limit

## slab_mode

reference: 2.0750579

| mesh | setting | cells | smallest step (m) | time step (s) | run (s) | error | estimate |
|---|---|---|---|---|---|---|---|
| uniform | 4e-08 | 320 | 1.000e-09 | 3.301e-18 | 0.22 | 3.10e-03 |  |
| uniform | 2.8e-08 | 456 | 1.000e-09 | 3.300e-18 | 0.24 | 1.23e-03 |  |
| uniform | 2e-08 | 640 | 1.000e-09 | 3.298e-18 | 0.30 | 1.12e-04 |  |
| uniform | 1.4e-08 | 916 | 1.000e-09 | 3.294e-18 | 0.38 | 3.49e-04 |  |
| uniform | 1e-08 | 1280 | 1.000e-09 | 3.286e-18 | 0.51 | 4.86e-04 |  |
| auto | 10 | 144 | 1.000e-09 | 3.301e-18 | 0.19 | 2.55e-03 |  |
| auto | 14 | 192 | 1.000e-09 | 3.301e-18 | 0.19 | 1.67e-03 |  |
| auto | 20 | 272 | 1.000e-09 | 3.299e-18 | 0.20 | 1.58e-03 |  |
| auto | 28 | 376 | 1.000e-09 | 3.296e-18 | 0.23 | 6.94e-04 |  |
| auto | 40 | 536 | 1.000e-09 | 3.289e-18 | 0.27 | 2.58e-04 |  |
| geometry | 10 | 136 | 1.000e-09 | 3.301e-18 | 0.18 | 1.21e-03 |  |
| geometry | 14 | 184 | 1.000e-09 | 3.301e-18 | 0.19 | 8.97e-04 |  |
| geometry | 20 | 272 | 1.000e-09 | 3.299e-18 | 0.22 | 1.06e-03 |  |
| geometry | 28 | 352 | 1.000e-09 | 3.296e-18 | 0.24 | 5.66e-04 |  |
| geometry | 40 | 496 | 1.000e-09 | 3.289e-18 | 0.28 | 2.95e-04 |  |
| geometry_node | 10 | 144 | 1.000e-09 | 3.301e-18 | 0.20 | 9.44e-03 |  |
| geometry_node | 14 | 192 | 1.000e-09 | 3.301e-18 | 0.21 | 6.99e-03 |  |
| geometry_node | 20 | 256 | 1.000e-09 | 3.299e-18 | 0.22 | 2.93e-03 |  |
| geometry_node | 28 | 352 | 1.000e-09 | 3.296e-18 | 0.25 | 1.58e-03 |  |
| geometry_node | 40 | 536 | 1.000e-09 | 3.289e-18 | 0.29 | 7.66e-04 |  |
| geometry_free | 10 | 128 | 1.000e-09 | 3.302e-18 | 0.19 | 9.27e-03 |  |
| geometry_free | 14 | 184 | 1.000e-09 | 3.301e-18 | 0.21 | 4.14e-03 |  |
| geometry_free | 20 | 248 | 1.000e-09 | 3.300e-18 | 0.22 | 9.25e-04 |  |
| geometry_free | 28 | 344 | 1.000e-09 | 3.297e-18 | 0.22 | 1.17e-03 |  |
| geometry_free | 40 | 488 | 1.000e-09 | 3.291e-18 | 0.29 | 9.39e-04 |  |
| adaptive_restriction | 0 | 136 | 1.000e-09 | 3.301e-18 | 0.19 | 1.21e-03 |  |
| adaptive_restriction | 1 | 180 | 1.000e-09 | 3.301e-18 | 0.18 | 7.86e-04 | 5.69e-04 |
| adaptive_restriction | 2 | 228 | 1.000e-09 | 3.299e-18 | 0.22 | 2.97e-04 | 8.09e-04 |
| adaptive_restriction | 3 | 296 | 1.000e-09 | 3.299e-18 | 0.21 | 1.72e-04 | 1.81e-04 |
| adaptive_restriction | 4 (check) | 600 | 6.667e-10 | 2.199e-18 | 0.72 | 9.48e-05 | 1.55e-04 |
| adaptive_jump | 0 | 136 | 1.000e-09 | 3.301e-18 | 0.17 | 1.21e-03 |  |
| adaptive_jump | 1 | 180 | 1.000e-09 | 3.301e-18 | 0.17 | 7.86e-04 | 5.69e-04 |
| adaptive_jump | 2 | 232 | 1.000e-09 | 3.299e-18 | 0.19 | 2.76e-04 | 7.71e-04 |
| adaptive_jump | 3 | 296 | 1.000e-09 | 3.299e-18 | 0.21 | 1.72e-04 | 1.65e-04 |
| adaptive_jump | 4 (check) | 600 | 6.667e-10 | 2.199e-18 | 0.74 | 9.47e-05 | 1.55e-04 |
cells for error 0.01: | uniform 320 | auto 144 | geometry 136 | geometry_node 144 | geometry_free 128 | adaptive_restriction 136 | adaptive_jump 136
cells for error 0.003: | uniform 324 | auto 144 | geometry 136 | geometry_node 254 | geometry_free 196 | adaptive_restriction 136 | adaptive_jump 136
cells for error 0.001: | uniform 470 | auto 326 | geometry 165 | geometry_node 459 | geometry_free 244 | adaptive_restriction 180 | adaptive_jump 180
cells for error 0.0003: | uniform 557 | auto 508 | geometry 491 | geometry_node - | geometry_free - | adaptive_restriction 228 | adaptive_jump 232
adaptive_restriction: the estimate bracketed the true error in 3 of 4 passes
adaptive_restriction: last pass 4 (check): 600 cells, error 9.48e-05, estimate 1.55e-04 (brackets); estimated error 1.55e-4 < tolerance 2.00e-4 (check pass, change 7.75e-5)
adaptive_jump: the estimate bracketed the true error in 2 of 4 passes
adaptive_jump: last pass 4 (check): 600 cells, error 9.47e-05, estimate 1.55e-04 (brackets); estimated error 1.55e-4 < tolerance 2.00e-4 (check pass, change 7.74e-5)
