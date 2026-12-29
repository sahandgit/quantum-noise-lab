# Methods and validation

## Model

Use the open-chain transverse-field Ising Hamiltonian

`H = -Σ_{j=0}^{n-2} Z_j Z_{j+1} - 0.8 Σ_{j=0}^{n-1} X_j`.

The ideal circuit is built from two repetitions of a layer containing
RY/RZ on all wires and CNOT on sequential neighbouring wires. L-BFGS-B
optimizes the ideal energy from a reproducible random start. This is not a
claim of globally optimal variational training; the exact eigenspectrum
bounds it.

Density matrices evolve by unitary conjugation and local CPTP channels.
The depolarizing channel is (1-p)ρ + p I/2 on one wire, with Kraus
operators sqrt(1-3p/4) I and sqrt(p/4) X,Y,Z. Amplitude damping has Kraus
operators diag(1,sqrt(1-d)) and sqrt(d)|0><1|. Base rates are p and d=p/2,
respectively. After each gate, both local channels act on each active wire.
Noise scaling uses p(s)=1-(1-p)^s and d(s)=1-(1-d)^s. In hardware an
experimentalist would need to characterize whether an implemented noise scale
preserves the ideal gate and whether model scaling is justified.

## Error mitigation and budgets

For scales s_i, Richardson coefficients are
`w_i = Π_{j ≠ i} (-s_j)/(s_i-s_j)`.
Consequently Σw_i=1 and Σw_i s_i^k=0 for 1≤k<m where m is the number
of noise scales. For each Pauli observable P_l with Hamiltonian coefficient
c_l, the energy estimator is Σ_i,l w_i c_l μhat_il. Independent Pauli
outcomes are ±1, with expectation μ and variance 1-μ². For N_il independent
shots, conditional variance is Σ (w_i c_l)²(1-μ_il²)/N_il.
Using Cauchy-Schwarz, the continuous minimum under a total shot budget is
achieved at N_il proportional to |w_i c_l| sqrt(1-μ_il²). This is an
established allocation principle, not claimed novel.

Uniform allocation, weighting by |w_i c_l|, and pilot allocation are
compared. Pilot data are independent binomial samples, with 16 shots per
cell and Jeffreys smoothing (k+0.5)/(16+1); those shots are not reused
in the production estimator to avoid adaptive reuse bias. Integer allocations
have a minimum one shot per cell and use largest-remainder rounding of the
remaining budget. All pilot and production samples count. The simulator
provides exact probabilities only to sample synthetic measurement outcomes,
not to choose allocation weights. The finite-shot target is the fixed ideal
circuit energy, not the true ground energy.

## Checks and limitations

- Bell state and analytical channel identities test absolute conventions.
- Bit-index matrix embedding is independent of the tensor conjugation code.
- A conservative compiler pass fuses adjacent identical ordered-wire unitaries and
  cancels identity products; full-matrix equivalence checks all input states.
  It preserves ideal action, not noise exposure or hardware-native synthesis.
- Positivity, trace, Hermiticity, reversed/non-adjacent wires, scaling
  semigroup (per channel), and variational bounds are exercised.
- Optional cross-check with PennyLane's default.mixed backend compares
  full density matrices.
- Interpolation cancellation, exact integer budgets, deterministic samples,
  and empirical unbiasedness tested.
- Per-trial RMSE includes bias and variance. Finite trial count means 
  differences between close methods should not be interpreted as statistically
  significant without uncertainty analysis.
- Dense state costs O(4^n) memory. No HPC scaling, compiled kernel, hardware
  benchmarking, gate folding, readout error, coherent drift, or correlated
  noise is claimed. Synthetic noise is idealized and known by construction.
- Optimization iterations are not included in the measurement budget because
  the comparison addresses a fixed observable at fixed parameters, not
  resource costs of complete VQE. Measurements are individual Pauli terms;
  hardware implementations may improve via commuting groups.

## Primary references

1. K. Temme, S. Bravyi and J. M. Gambetta, "Error Mitigation for Short-Depth
   Quantum Circuits," Phys. Rev. Lett. 119, 180509 (2017).
   https://doi.org/10.1103/PhysRevLett.119.180509
2. Y. Li and S. C. Benjamin, "Efficient Variational Quantum Simulator
   Incorporating Active Error Minimization," Phys. Rev. X 7, 021050 (2017).
   https://doi.org/10.1103/PhysRevX.7.021050

The papers establish zero-noise extrapolation and motivate variational
simulation under noise. This software reproduces the central estimator setup
on its own model, not exact numerical experiments from either paper.
