# Quantum Noise Lab

A reproducible, AI-assisted engineering portfolio prototype for noise-aware
quantum simulation, finite-shot benchmarking, and zero-noise extrapolation
(ZNE). It explores a practical question: **when does error mitigation actually
improve an observable under an equal measurement budget?**

![Finite-shot bias and RMSE](results/benchmark.png)

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -e '.[test]'
pytest -q
qnoiselab --out results --seed 2026 --trials 1000 --shots 12000
# Optional independent framework cross-check:
pip install -e '.[test,quantum]'
pytest -q tests/test_pennylane.py
```

## What's implemented

- Tensor-local density-matrix simulator supporting arbitrary ordered wires,
  parameterized gates, depolarizing and amplitude-damping channels.
- Independent brute-force computational-basis embedding reference engine
  implemented without tensor-axis operations. Optional PennyLane mixed-state
  cross-check translates channel parameter conventions explicitly.
- Repeated finite-shot estimates of a 4-qubit open-chain transverse-field Ising
  energy with a 2-layer, 22-gate variational circuit. The ideal circuit is
  optimized once and kept fixed throughout experiments; exact eigenspectrum
  supplies an additional independent physical reference.
- Richardson extrapolation at scale 1, 2, 3, with uniform, coefficient-weighted,
  or independent pilot-informed shot allocation. All strategies use the same
  shot budget and pilot costs count against the budget.
- Conservative adjacent-unitary fusion and identity cancellation pass with full
  operator equivalence tests (ideal circuits only; not a hardware-native compiler).
- Deterministic seeds, separately sampled trials, JSON and publication-ready plot,
  unit tests, and GitHub Actions configuration.

## Measured results

Seed 2026; 1,000 repetitions per condition; 12,000 shots each; 4 qubits.
Ideal variational energy: -4.144257. Exact diagonalization ground energy:
-4.145561. Ansatz gap: approximately 0.00130. Tensor and dense reference
agree to machine precision over the benchmark grid. The optimizer reached its
configured iteration limit (2,142 function evaluations, success flag false);
its fixed final circuit is benchmarked rather than claiming convergence.

| Noise p | Raw RMSE | Linear ZNE | Quadratic uniform | Quadratic coefficient | Quadratic pilot |
|---:|---:|---:|---:|---:|---:|
| .002 | .1199 | .1350 | .3288 | .3055 | .3159 |
| .008 | .4232 | .1516 | .3507 | .3308 | .3242 |
| .020 | .9620 | .2956 | .3851 | .3658 | .3568 |
| .050 | 1.9577 | 1.0601 | .7161 | .6884 | .6991 |
| .100 | 2.8910 | 2.2672 | 1.8253 | 1.7910 | 1.8164 |

These data show why greater extrapolation order is not automatically better.
At very weak noise, raw sampling wins; linear mitigation wins at moderate
noise; at higher noise quadratic becomes competitive, but high-order
variance and residual bias remain substantial. Pilot allocation gives no
universal benefit over coefficient weighting. See the complete
[benchmark results](results/benchmark.json) and [methods](docs/methods.md).

## Scope and provenance

Richardson extrapolation and variance-optimal allocation are established
techniques; the contribution is the integrated reproducible engineering
testbed and equal-budget comparison, **not a new mitigation algorithm**. This
is a classical density-matrix simulation, not hardware execution, a fault
tolerance demonstration, an industrial deployment, or a GPU speedup claim.
No real-device calibration is represented. Independent Pauli measurements
are modeled, not commuting measurement-group optimizations. See limitations
in the methods document.
See the [local verification record](results/verification.md) for the actually
executed test suite and framework comparison.

This portfolio prototype was developed with AI assistance to demonstrate
research software and reproducibility practices; it is distinct from peer-reviewed
research or professional quantum hardware work. MIT license for project code.
