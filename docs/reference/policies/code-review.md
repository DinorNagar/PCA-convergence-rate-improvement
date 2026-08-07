# Code Review Policy

This is a personal research repo for PCA convergence-rate experiments (Oja's algorithm,
VR-PCA, power iteration) run against NumPy/TensorFlow.

Review pull requests for:

- **Correctness** — numerical bugs, wrong shapes/axes, off-by-one iteration counts,
  broken convergence logic.
- **Performance** — unnecessary recomputation inside hot loops, avoidable Python-level
  loops over array data that should be vectorized, redundant norm/matmul calls.
- **Clarity** — unclear variable names, missing comments on non-obvious math.

This repo has no security, tenancy, or migration surface — skip those dimensions.
