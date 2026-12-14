# GLP-1RA initiation and obesity-associated cancer

Python scripts for analyzing incident obesity-associated cancer among adults who initiated a GLP-1 receptor agonist, initiated an alternative anti-obesity medication (AOM), or used neither. The primary analysis compares GLP-1RA and alternative AOM initiators at a 12-month landmark. A second analysis uses nonusers as the comparison group.

- [run_analysis.py](run_analysis.py) matches participants at baseline, constructs landmark cohorts, fits cause-specific Cox models, and estimates cumulative incidence and risk differences. It also runs the subgroup, control outcome and sensitivity analyses.
- [plot_figures.py](plot_figures.py) draws Figures 1 and 2 and Supplementary Figures 1 through 5 from the analysis summaries.

## Installation

Use Python 3.12.

```bash
git clone https://github.com/yanfei-hub/GLP1RA-Obesity-Associated-Cancer.git
cd GLP1RA-Obesity-Associated-Cancer
python -m pip install -r requirements.txt
```

## Quick start

Run both analyses and generate all seven figures using simulated data.

```bash
python run_analysis.py --demo --out example
```

The figures are saved in `example/figures/` as PDF and PNG files.

## Input files

For study data, create two folders under `data/`, named `active_aom/` and `nonuser_benchmark/`. Each folder contains the following files.

| File | Contents |
|---|---|
| `cohort.csv` | One row per eligible participant. The required columns are listed in `BASE` and `FEATURES` in [run_analysis.py](run_analysis.py). |
| `diagnoses.csv` | One row per diagnosis with columns `Row`, `Site` and `Date`. The integer `Row` links to the cohort. Use the site names in `SITES` and dates in YYYY-MM-DD format. |

The underlying Epic Cosmos records are restricted and are not included.

## Analysis and figures

Use a new output folder for each analysis. The following command writes the summary tables for each comparison and draws all figures.

```bash
python run_analysis.py --input data --out results
```

To run the two steps separately, add `--no-plots` to the analysis command, then run the plotting script on the saved summaries.

```bash
python plot_figures.py --input results
```

To redraw selected figures, specify their numbers.

```bash
python plot_figures.py --input results --figures 1 2 S4 S5
```

| Figure | Analysis | Source files in each results folder |
|---|---|---|
| 1 | Composite, site-specific and control outcomes | `effects.csv`, `S07A.csv` |
| 2 | Alternative landmarks | `effects.csv` |
| S1 | Cohort selection | `S10.csv` |
| S2 | Propensity score distributions | `ps_histogram.csv`, `S09A.csv` |
| S3 | Cumulative incidence | `cif.csv`, `Table_2.csv` |
| S4 | Control outcome definitions | `S07A.csv` |
| S5 | Change in body mass index | `S08D.csv` |
