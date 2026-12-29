# Local verification

- Python 3.12, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8 for the full benchmark.
- All 23 pytest cases passed in a second local environment with NumPy 2.6.0,
  SciPy 1.18.1, pytest 9.2.0 and PennyLane 0.45.1.
- Optional default.mixed framework cross-check: max matrix-element discrepancy
  9.97e-14 (see pennylane_check.json; tolerance 1e-10).
- GitHub Actions configuration supplied; hosted execution must be verified
  separately after publication.
