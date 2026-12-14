# Statistical methods

## Baseline design

The propensity model uses an averaged stochastic gradient logistic classifier with L2 regularization. Assign validation using the original mixed integer hash modulo five. Standardize using streamed training means and population standard deviations. Fit six epochs for each candidate penalty, preserve within-chunk seeded permutations, and choose the minimum held-out log loss among candidates beating the intercept-only validation loss. Refit on all eligible rows. Features use float32 storage and standardized values and scores use float64. Numerical clipping is separate from support restriction.

The overlap interval is the intersection of the arm-specific 1st through 99th percentile intervals. Match without replacement within calendar year and quarter on the logit score. The caliper equals 0.15 times the square root of the mean of the two within-arm sample variances of logit scores in overlap. The program orders treated candidates by initial nearest distance with seeded tie-breaking. It uses a stable sort of controls and an availability tree. Equal-distance controls resolve to the lower available sorted position.

The SMD is the treated mean minus comparator mean divided by the square root of the average of the arm-specific population variances. The source returns zero for a negligible denominator. Inspect constant variables before interpretation. The output separates the full baseline population, baseline matched pairs and retained 12-month pairs.

## Hazards and absolute risks

The matched analysis assigns a weight of one to everyone. It uses no censoring weights. The binary Cox fit uses Breslow ties and a sandwich covariance clustered on pair. It applies the original finite-cluster correction and retains the model-based fallback if the sandwich standard error is nonpositive or nonfinite. A separate postmatching model adjusts for age, female sex, logged hospital and encounter counts, anticoagulant use, aspirin, smoking, metformin, insulin, prediabetes, cardiovascular diagnosis and screening. It standardizes nonconstant covariates, leaving treatment binary.

Observation ends at the earlier of the registry interval end and the administrative cutoff. An event on that day counts. Cancer takes precedence over death on a shared date. Death closes cause-specific follow-up and competes in the Aalen-Johansen estimator. The at-risk set includes events and censoring on the current day. Time horizons use 365.25 days per year. Observed follow-up is duration to first event, death or censoring, in months of 30.4375 days.

Report GLP-1RA minus comparator risk. Table 1 uses percentage points. Table 2 reports arm risks as percentages and differences per 1,000. Table 2 uses 500 whole-pair bootstrap draws with replacement, no score refit or rematching, and percentile limits at 2.5% and 97.5%. Both arms share the same replicate counts. The resampling seed is configurable in `config/study.toml`. The daily implementation checks its point estimates against the original event-time estimator to within 1e-10.

The composite and controls use ordinary 95% intervals. For 12-month site rows the display uses two-sided Bonferroni limits, with 13 sites overall and in women and 10 in men per design. Benjamini-Hochberg q-values use finite site p-values within the same groups. The main analysis uses the prespecified composite. Separate individual-site results should not be summed to obtain composite case counts.

## Secondary and sensitivity analyses

* Restrict initiators to Saxenda, Wegovy or Zepbound with matching ingredient, and active comparators to Qsymia or Contrave. Retain registry-sampled nonusers. The targeted active product engine additionally calibrates the training intercept to treatment prevalence separately for each candidate and final fit. The nonuser version uses the ordinary fit.
* The diabetes restriction excludes type 1 diabetes, insulin, sulfonylureas, DPP-4 inhibitors, SGLT2 inhibitors or a measured maximum baseline HbA1c of at least 6.5%. Missing HbA1c does not trigger exclusion. Both restrictions use new baseline fits and confirmed-site timing.
* Controls begin in the primary cancer landmark roster. Exclude both pair members if either has a diagnosis of the relevant control through the landmark. Expanded exclusions add skin cancer history or cholecystectomy, respectively. Count first recorded control diagnoses after entry. The sex-specific analyses apply the same exclusions within each population.
* Agent and calendar-year strata use the initiating member's label for the pair. Use observed follow-up and retain original pair clustering. Sparse stratum estimates are flagged when either arm has fewer than 11 events.
* Crossover starts at the landmark in comparators still without a subsequent record. The first 60-day supply gap starts at index among baseline-matched initiators with a valid index-day fill. Death competes in both calculations. BMI changes use only participants with both baseline and window-specific measurements.
