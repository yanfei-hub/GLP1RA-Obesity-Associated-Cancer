# Reproducibility

## Environment

The workflow was tested with Python 3.12 and the direct dependencies in [requirements.txt](../requirements.txt). Create a local environment with `python3.12 -m venv .venv`. Activate it with `source .venv/bin/activate` on macOS or Linux, or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Follow the [quick start](../README.md#run-the-example).

## Consistent runs

- Keep the configuration, input row order, feature order and fold keys fixed when comparing models. The seeded training algorithm also depends on chunk size. For comparisons across machines, set `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to 1 before starting Python.
- For `--frozen`, use full-precision baseline scores and an ordered pair roster for each population. The code checks uniqueness, treatment direction, exact strata, overlap and caliper. Restricted cohorts are still rematched unless skipped explicitly.
- Use a fresh results directory for each run. The manifest records configuration and analysis status. If plotting fails after the analysis completes, rerun with `--plot-only` and the same output path. The plotting functions consume summaries only.
- The workflow processes one design at a time. It uses temporary memory maps for the design matrix and scores. The cohort and diagnosis arrays also require memory. Keep input files, working space and outputs within the approved data environment.
- Compare the same population, outcome date rule, landmark, support and units across runs. Table 1 expresses risk differences in percentage points. Table 2 uses differences per 1,000.

## Tests and scope

The tests cover baseline matching, pair retention, event dates, tied events, survival estimation, bootstrap resampling and figure export. The integration test runs the complete synthetic workflow and redraws a single figure from summaries alone.

The example checks the software using generated records. Reproducing study estimates requires the original input population, coding rules, ordered records and analysis settings. Figure layouts are generated in Python. The study images and published numerical estimates are not inputs to the plots.
