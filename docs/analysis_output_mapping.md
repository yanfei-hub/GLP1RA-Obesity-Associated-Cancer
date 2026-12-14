# Table and figure map

Each design has its own directory of CSV files. Select the relevant population (`all`, `female`, `male`) and variant (`base`, `products`, `diabetes`) where available. Summary names omit the .csv extension.

| Manuscript item | Analysis | Module and output |
|---|---|---|
| Methods, baseline | Eligibility, PS, matching | inputs, matching, validation |
| Figure 1 | Composite and site hazards by sex, two controls | figures.main_one, effects and S07A |
| Figure 2, accrual windows | Three start dates in six baseline fits | figures.main_two, effects |
| Table 1 | Site and composite risk differences | analysis, Table_1 |
| Table 2 | Overall risks and uncertainty | bootstrap, Table_2 |
| S1, S2, S3 tables | Design and coding definitions | study_design and data_dictionary |
| S2A and S2B | Index products | products, S02A and S02B |
| S4 | Balance | matching, S04 |
| S5A | HbA1c and medication coverage | analysis.describe, S05A |
| S5B and product sensitivity | Restricted refits | analysis.restrict, S05B and products_sensitivity |
| S6 | Nine versus thirteen sites | analysis.run_group, S06 |
| S7A and S7B | Controls and exclusions | analysis.controls, S07A and S07B |
| S8A and S8B | Initial agent, individual year and follow-up support | analysis.followup_summary, S08A and S08B |
| S8C | Subsequent GLP-1RA records and refill gaps | medications.aj, S08C and S08C_support |
| S8D | BMI trajectories | medications.measured, S08D |
| S9A | Support and retention | analysis.baseline, S09A |
| S9B and S11 | Characteristics of eligible unmatched and retained initiators | analysis.describe, S09B_S11 |
| S9C | Postmatching adjustment | survival.fit_breslow_pair_cluster, S09C |
| S10 | Baseline pair losses | analysis.eligibility, S10 |
| S12 | Two event-date rules | inputs.confirm, S12 |
| S13 | Attribution of component events | components.count_sites, S13 |
| Figure S1 | Cohort flow and eligibility | figures.sf1, S10 |
| Figure S2 | Before and after density plus baseline disposition | figures.sf2, ps_histogram and S09A |
| Figure S3 | Incidence from the landmark | figures.sf3, cif and Table_2 |
| Figure S4 | Control estimates | figures.sf4, S07A |
| Figure S5 | Median within-person BMI changes | figures.sf5, S08D |

## Plot inputs

Each plotting function consumes pandas data frames. Both designs use the same field names. The plot-only command reads these from the output directory.

* Figures 1 and 2 use Design, Population, CancerSite, LagMonths, Cox_status, Cox_hr, Cox_ci_lower and Cox_ci_upper. The site rows add BonferroniLow and BonferroniHigh. Control rows use Definition equal to diagnosis or expanded.
* Figure S1 uses Months, Arm, IndividuallyEligible, Retained and Events. Figure S2 uses Phase, Arm, Left, Right and Density with baseline counts from S09A.
* Figure S3 uses Day, Arm and AalenJohansenCIF plus exact GLP1_CIF_percent and Comparator_CIF_percent by HorizonYears. The curve grid is sampled every 30 days. Horizon labels come directly from estimates.
* Figure S4 uses Design, Population, CancerSite, Definition, Cox_hr, Cox_ci_lower and Cox_ci_upper. Figure S5 uses Design, Arm, Month and Change. For a partial redraw, keep the original run.json file and the requested input summaries in each design folder. See the [figure selection examples](../README.md#redraw-figures).
