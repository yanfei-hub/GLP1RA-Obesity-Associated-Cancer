# GLP-1RA initiation and obesity-associated cancer

Python code for estimating cancer incidence after initiation of a GLP-1 receptor agonist, including tirzepatide under the study definition, in adults with obesity. The primary comparison uses initiators of an alternative anti-obesity medication (AOM). A separate analysis compares initiators with eligible nonusers.

The workflow fits propensity scores, matches participants at baseline, applies landmark eligibility, estimates hazards and cumulative incidence, and creates **two main figures and five supplementary figures**. All plots are drawn from computed CSV summaries.

## Run the example

Use Python 3.12 in a fresh environment. From the repository root, run the following commands.

```bash
python -m pip install -r requirements.txt
python run_analysis.py --demo --out demo
```

Open `demo/figures/` for all seven figures as PDF and 320 dpi PNG. The example generates synthetic observations in memory and runs both designs. It needs no database or study files. The simulated estimates have no clinical interpretation.

## Redraw figures

Reuse a completed analysis without repeating matching or model fitting. The first command redraws all seven figures. The second redraws only the control outcome and BMI panels.

```bash
python run_analysis.py --plot-only --out demo
python run_analysis.py --plot-only --out demo --figures S4 S5
```

| Figure | Content | Input summaries per design |
|---|---|---|
| 1 | Composite, site-specific and control outcomes by sex and comparator | `effects.csv`, `S07A.csv` |
| 2 | Hazard ratios at 0, 6 and 12 months | `effects.csv` |
| S1 | Cohort selection and landmark eligibility | `S10.csv` |
| S2 | Propensity score distributions and matching | `ps_histogram.csv`, `S09A.csv` |
| S3 | Cumulative incidence after the 12-month landmark | `cif.csv`, `Table_2.csv` |
| S4 | Control outcomes under two exclusion definitions | `S07A.csv` |
| S5 | Median within-person BMI change from index | `S08D.csv` |

## Analyze study data

Prepare baseline-eligible cohorts using the [input dictionary](docs/data_dictionary.md). Place `cohort.csv` and `diagnoses.csv` in each of the folders `active_aom/` and `nonuser_benchmark/` under the input root. Choose a new output directory for each analysis.

```bash
python run_analysis.py --input ../inputs --out ../results
```

Each design produces a folder of CSV summaries. The output root contains a run manifest (`run.json`) and a shared `figures/` directory. See the [table and figure map](docs/analysis_output_mapping.md) for individual outputs.

| Option | Use |
|---|---|
| `--config FILE` | Override [study parameters](config/study.toml) |
| `--frozen` | Read supplied full baseline scores and ordered pairs for the overall and sex-specific analyses |
| `--skip-restrictions` | Omit the two restricted-cohort refits |
| `--no-plots` | Stop after writing the analysis summaries |
| `--figures 1 2 S3` | Write only the selected figures |

## Analysis

Each comparator design has separate overall, female and male propensity models. Both members of a baseline pair must be eligible at the selected landmark. The primary analysis starts at 12 months. It uses a cause-specific Cox model with unit weights and pair-clustered standard errors. Aalen-Johansen estimates account for death as a competing event. The bootstrap resamples complete pairs.

Read the [study design](docs/study_design.md), [statistical methods](docs/statistical_methods.md) and [reproducibility notes](docs/reproducibility.md) for implementation details.

| Source in [src/glp1ra_cancer](src/glp1ra_cancer) | Function |
|---|---|
| `inputs.py`, `products.py` | Input validation, cancer confirmation and medication classification |
| `matching.py` | Propensity fitting, common support, matching and balance |
| `survival.py`, `bootstrap.py` | Risk sets, hazard ratios, cumulative incidence and confidence intervals |
| `components.py`, `medications.py` | Cancer components, medication records and BMI |
| `analysis.py` | Study populations, controls, sensitivity analyses and summary tables |
| `figures.py` | Forest plots, cohort flow, score distributions and trajectories |
| `synthetic.py` | Synthetic example generator |

Run `python -m pytest -q` for the statistical checks and end-to-end example. Use `python -m pytest -q -m "not integration"` to skip the full demo.

## Data availability and citation

The study used restricted Epic Cosmos data. Researchers need independent data access and compatible extracts to estimate results for the study population. This repository contains Python analysis and plotting code. It includes no patient records, study results, database connections or extraction scripts.

For citation, see [CITATION.cff](CITATION.cff). For questions about the study or reuse permissions, contact the corresponding author through the associated article. See the [permissions notice](LICENSE).
