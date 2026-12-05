# Datasets

The repository does not ship market data. This directory documents the layout
used by scripts and benchmarks:

```text
datasets/
├── synthetic/     # generated returns, paths, covariance matrices
├── market/        # downloaded or licensed market snapshots (git-ignored)
├── portfolios/    # weights and holdings for portfolio labs
├── scenarios/     # stress scenarios and shock vectors
└── reference/     # high precision reference values
```

## Rules

- Never commit licensed market data. `datasets/market/raw/` is git-ignored.
- Record the seed and generator version for synthetic data.
- Store high precision reference values (for example from `mpmath`) as text with
  at least 17 significant digits.
- Keep samples small; large datasets belong in release assets or object
  storage, not in git history.
