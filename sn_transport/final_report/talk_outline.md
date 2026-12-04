# 20-minute talk outline (maps to the final report)

About 15 slides, about 18 minutes of talking, and 2 minutes for questions. Each slide reuses a report figure and its bold caption lead as the slide headline.

| # | Slide headline | Figure / content | Report section | Time |
|---|---|---|---|---|
| 1 | Gradient-enhanced GP surrogates for inverse transport UQ | Title | – | 0:30 |
| 2 | Production transport runs take hours, so surrogate run budgets matter | Motivation: shielding data, why a surrogate, why calibrated error bars | 1 | 1:00 |
| 3 | Infer layer properties from exit currents | Slab schematic (Fig. 1), unknowns, data, noise 1 % / 0.3 % / 5 % | 2.1–2.2 | 1:30 |
| 4 | The beam angle carries depth information | `fig_angle_sensitivity.png` | 2.1 | 1:00 |
| 5 | Five of seven directions are informed: a curved ridge | Singular values; dielectric–core trade-off | 2.3 | 1:00 |
| 6 | Replace the solve inside the likelihood | Likelihood equations (mean-only vs s²-aware, bias + covariance) | 3.3 | 1:30 |
| 7 | One adjoint solve gives 7 numbers per training point | GP vs GE-GP, cost ratio 1.45 | 3.1–3.2 | 1:00 |
| 8 | A curved ridge makes a random walk slow | Numbers: condition number 9×10⁴; a global proposal is ~40× too wide across the ridge, so AM accepts about 1 % of moves | 3.5 | 1:30 |
| 9 | The original Metropolis runs were too short, not broken | `fig_sampler_convergence.png`: all three samplers converge by ~2×10⁵ solves. Physical-coordinate AM is the most efficient in 7D; HMC is the most reliable (92 % vs 2 % acceptance, monotone R̂) and scales better with dimension | 3.5 | 1:30 |
| 10 | The reference posterior: 8 chains agree | `fig_reference.png` (or `fig_sampler_marginals.png`) | 4 | 1:00 |
| 11 | 2D: GE-GP needs 4× fewer solves (2.8× less transport time) | `fig_2d_accuracy.png` | 5.1 | 1:30 |
| 12 | 2D: modeling the S16 bias calibrates the FOM; GE-GP is calibrated at small N | `fig_calib_v2.png` | 5.2 | 1:30 |
| 13 | 6D: GE-GP at N=40 ≈ GP at N=160 | `fig_6d_emulator.png` + `fig_6d_w1.png` | 5.3–5.4 | 1:30 |
| 14 | 6D coverage (R=30): GE-GP is calibrated like the full-order model; GP mean-only is not | `fig_6d_coverage.png`; mention that the s² likelihood can trap chains in prior-corner modes | 5.4–5.5 | 1:00 |
| 15 | Conclusions, limitations, next steps | Discussion bullets | 6–7 | 1:30 |
| – | Questions | Backup slides: verification table, rejected ideas, divergences | 4, 5.3 | 2:00 |

Likely questions to prepare for:
- "So did you need HMC?" No. With about 4× the original budget, Metropolis converges and was cheaper here. HMC is kept for its reliability, its better scaling with dimension, and because its gradients are nearly free.
- Why not NUTS? Fixed-length HMC with a randomized trajectory was enough. NUTS would remove the trajectory-length tuning.
- Where do the divergences happen? 125 in 24k draws; the chains still agree. Expect them near the c_D bound.
- Wall-clock time: the FOM is only 2 ms here, so the fit cost dominates; for hour-long solves the solve count is what matters.
- Why does s² under-correct? The GP variance is too small at the prior-box faces (z-rms 2.3 vs 1.6 in the interior).
