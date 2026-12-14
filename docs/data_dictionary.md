# Analytic input dictionary

Use one folder per design, named `active_aom` or `nonuser_benchmark`. Each folder contains two UTF-8 CSV files with headers. The same participants may appear across designs. Never append the designs before fitting. All linkage occurs inside the approved environment.

## cohort.csv

One baseline-eligible participant per row. Keep the original stream order. The 106 columns below include 77 propensity features and 29 linkage, treatment, follow-up and descriptive fields. Supply every header, including those with missing values. An empty optional date denotes no qualifying record. Never substitute an empty column for an unavailable domain. Dates are calendar dates in YYYY-MM-DD format. Missing numeric observations use empty cells.

| Variable | Description | Type | Coding | Unit | Analysis |
|---|---|---|---|---|---|
| `Row` | Study-local linkage token | integer | Unique within design | none | All |
| `FoldKey` | Local stable input to the validation hash | integer | Unique, same mapping and row order as the original fit for replay | none | PS refit |
| `Treatment` | Assigned arm at index | integer | 1 GLP-1RA, 0 comparator | none | All |
| `Agent` | Initial medication subclass | string | See agent list below | none | Products, strata |
| `Product` | Recorded index product text | string | Blank if no name. Review ambiguous entries locally | none | Products |
| `HbA1cMax` | Highest valid pre-index HbA1c in 365 days | number | 3 to 20, blank if unavailable | % | Diabetes, selection |
| `Encounters` | Baseline encounter count | integer | Nonnegative | encounters | PS check, S11 |
| `Admissions` | Baseline hospital admission count | integer | Nonnegative | admissions | PS check, S11 |
| `RegistrySample` | Comparator sampled from eligible registry dates | integer | 1 yes, 0 otherwise | none | Product restriction |
| `IndexSupply` | Usable duration for an index-day fill | number | 1 to 365, blank if unavailable | days | Refill gaps |
| `Index` | Time zero for assigned arm | date | Required | day | Follow-up |
| `RegistryEnd` | End of the active observation interval covering index, before or at the administrative cap | date | Required | day | Follow-up |
| `Death` | Earliest recorded death, including discharge as deceased | date | Optional | day | Follow-up |
| `Skin` | First recorded nonmelanoma skin cancer diagnosis | date | Optional | day | Controls |
| `Gallstones` | First gallbladder disease or gallstone diagnosis | date | Optional | day | Controls |
| `SkinHistory` | First qualifying personal history of skin cancer | date | Optional | day | Controls |
| `Cholecystectomy` | First qualifying cholecystectomy | date | Optional | day | Controls |
| `FirstUse` | First comparator GLP-1RA record after index | date | Optional | day | Medication use |
| `FirstFill` | First eligible dispensing on or after index | date | Optional | day | Medication use |
| `UnknownSupply` | First subsequent dispensing with unknown duration | date | Optional | day | Medication use |
| `Gap60` | First completed 60-day gap in recorded supply | date | Optional | day | Medication use |
| `BMI0` | Last valid measured BMI 1 to 365 days before index | number | 10 to 100 or missing | kg/m² | Descriptive BMI |
| `BMI6` | Last valid measured BMI from 45 days before the month 6 target through that date | number | 10 to 100 or missing | kg/m² | Descriptive BMI |
| `BMI12` | Last valid measured BMI from 45 days before the month 12 target through that date | number | 10 to 100 or missing | kg/m² | Descriptive BMI |
| `BMI24` | Last valid measured BMI from 45 days before the month 24 target through that date | number | 10 to 100 or missing | kg/m² | Descriptive BMI |
| `BMI36` | Last valid measured BMI from 45 days before the month 36 target through that date | number | 10 to 100 or missing | kg/m² | Descriptive BMI |
| `BMI48` | Last valid measured BMI from 45 days before the month 48 target through that date | number | 10 to 100 or missing | kg/m² | Descriptive BMI |
| `BMI60` | Last valid measured BMI from 45 days before the month 60 target through that date | number | 10 to 100 or missing | kg/m² | Descriptive BMI |
| `BMI72` | Last valid measured BMI from 45 days before the month 72 target through that date | number | 10 to 100 or missing | kg/m² | Descriptive BMI |

The measurement windows used for longitudinal BMI are separate from the propensity-model BMI fields. In the source, same-day measurements use latest time first, then recorded BMI over a calculated value and the original deterministic record order. Do not derive the baseline model BMI from the later measurement audit.

### Propensity features

The order below is the model input order. Supply the precomputed baseline values. Binary fields use 0 for absence and 1 for presence. Measurements and utilization summaries refer to the baseline lookback unless specified. A coded history is an indicator in the eligible extract, not a request to mine raw clinical records. The sex-specific models omit both sex indicators. Standardization follows the original streaming estimator.

| Variable | Description | Type | Coding | Unit | Analysis |
|---|---|---|---|---|---|
| `AgeAtIndex` | Age at index | number | At least 18 | years | Baseline PS |
| `AgeAtIndexSquared` | Squared age | number | Age squared | years² | Baseline PS |
| `BaselineBmiImputed` | Model BMI | number | 35 if missing | kg/m² | Baseline PS |
| `BaselineBmiSquared` | Squared model BMI | number | After imputation | (kg/m²)² | Baseline PS |
| `BaselineBmiMissing` | Baseline BMI missing | number | ln(1 + count), missing count treated as 0 | log count | Baseline PS |
| `LogDaysFromObesityDiagnosis` | Time from obesity diagnosis | number | ln(1 + max(days, 0)), missing days treated as 0 | log days | Baseline PS |
| `IndexYearCentered` | Calendar year at index | number | Year minus 2020 | years | Baseline PS |
| `IndexYearCenteredSquared` | Squared centered year | number | (Year minus 2020)² | years² | Baseline PS |
| `IndexQ2` | Index quarter 2 | integer | 0 or 1 | indicator | Baseline PS |
| `IndexQ3` | Index quarter 3 | integer | 0 or 1 | indicator | Baseline PS |
| `IndexQ4` | Index quarter 4 | integer | 0 or 1 | indicator | Baseline PS |
| `SexFemale` | Female sex | integer | 0 or 1 | indicator | Baseline PS |
| `SexOtherUnknown` | Other or unknown sex | integer | 0 or 1 | indicator | Baseline PS |
| `RaceBlack` | Race, Black | integer | 0 or 1 | indicator | Baseline PS |
| `RaceAsian` | Race, Asian | integer | 0 or 1 | indicator | Baseline PS |
| `RaceAmericanIndianAlaskaNative` | Race, American Indian Alaska Native | integer | 0 or 1 | indicator | Baseline PS |
| `RaceNativeHawaiianPacificIslander` | Race, Native Hawaiian Pacific Islander | integer | 0 or 1 | indicator | Baseline PS |
| `RaceOtherUnknown` | Race, Other Unknown | integer | 0 or 1 | indicator | Baseline PS |
| `Multiracial` | Multiple recorded races | integer | 0 or 1 | indicator | Baseline PS |
| `EthnicityHispanic` | Hispanic ethnicity | integer | 0 or 1 | indicator | Baseline PS |
| `EthnicityUnknown` | Ethnicity unknown | integer | 0 or 1 | indicator | Baseline PS |
| `LogBaselineEncounterCount` | Baseline log Encounter Count | number | ln(1 + count), missing count treated as 0 | log count | Baseline PS |
| `LogBaselineEncounterDays` | Baseline log Encounter Days | number | ln(1 + count), missing count treated as 0 | log count | Baseline PS |
| `LogBaselineEncounterMonths` | Baseline log Encounter Months | number | ln(1 + count), missing count treated as 0 | log count | Baseline PS |
| `LogBaselineHospitalAdmissionCount` | Baseline log Hospital Admission Count | number | ln(1 + count), missing count treated as 0 | log count | Baseline PS |
| `LogBaselineHospitalAdmissionDays` | Baseline log Hospital Admission Days | number | ln(1 + count), missing count treated as 0 | log count | Baseline PS |
| `BaselineSmoking` | Diagnosis-coded tobacco exposure | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineAlcoholUse` | Alcohol-related diagnosis | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineHypertension` | Baseline Hypertension | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineHyperlipidemia` | Baseline Hyperlipidemia | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineCardiovascularDx` | Baseline Cardiovascular Dx | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineChronicKidneyDisease` | Baseline Chronic Kidney Disease | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineLiverDisease` | Baseline Liver Disease | integer | 0 or 1 | indicator | Baseline PS |
| `BaselinePancreatitis` | Baseline Pancreatitis | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineObstructiveSleepApnea` | Baseline Obstructive Sleep Apnea | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineGERD` | Baseline GERD | integer | 0 or 1 | indicator | Baseline PS |
| `BaselinePCOS` | Baseline PCOS | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineAsthma` | Baseline Asthma | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineCOPD` | Baseline COPD | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineInflammatoryBowelDisease` | Baseline Inflammatory Bowel Disease | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineViralHepatitis` | Baseline Viral Hepatitis | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineNAFLD` | Baseline NAFLD | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineCirrhosis` | Baseline Cirrhosis | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineGallstoneDisease` | Baseline Gallstone Disease | integer | 0 or 1 | indicator | Baseline PS |
| `BaselinePrediabetes` | Baseline Prediabetes | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineType1Diabetes` | Baseline Type1 Diabetes | integer | 0 or 1 | indicator | Baseline PS |
| `HistoryBariatricSurgery` | History of bariatric surgery | integer | 0 or 1 | indicator | Baseline PS |
| `HistoryFamilyMalignancy` | Family history of malignancy | integer | 0 or 1 | indicator | Baseline PS |
| `HistoryHysterectomy` | History of hysterectomy | integer | 0 or 1 | indicator | Baseline PS |
| `HistoryOophorectomy` | History of oophorectomy | integer | 0 or 1 | indicator | Baseline PS |
| `HistoryHIV` | History of HIV | integer | 0 or 1 | indicator | Baseline PS |
| `HistoryTransplant` | History of transplant | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineVenousThromboembolism` | Baseline Venous Thromboembolism | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineCancerScreening` | Diagnosis-coded screening encounter | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineDepression` | Baseline Depression | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineAnxiety` | Baseline Anxiety | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineBipolarDisorder` | Baseline Bipolar Disorder | integer | 0 or 1 | indicator | Baseline PS |
| `BaselinePsychosis` | Baseline Psychosis | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineMetformin` | Baseline Metformin | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineInsulin` | Baseline Insulin | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineSulfonylurea` | Baseline Sulfonylurea | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineSGLT2Inhibitor` | Baseline SGLT2 Inhibitor | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineDPP4Inhibitor` | Baseline DPP-4 Inhibitor | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineStatin` | Baseline Statin | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineRaasInhibitor` | Baseline RAAS Inhibitor | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineHormoneTherapy` | Baseline Hormone Therapy | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineAspirin` | Baseline Aspirin | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineNSAID` | Baseline NSAID | integer | 0 or 1 | indicator | Baseline PS |
| `BaselinePPI` | Baseline PPI | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineSystemicCorticosteroid` | Baseline Systemic Corticosteroid | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineAntidepressant` | Baseline Antidepressant | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineAntipsychotic` | Baseline Antipsychotic | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineOralContraceptive` | Baseline Oral Contraceptive | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineSERM` | Baseline SERM | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineAromataseInhibitor` | Baseline Aromatase Inhibitor | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineImmunosuppressant` | Baseline Immunosuppressant | integer | 0 or 1 | indicator | Baseline PS |
| `BaselineAnticoagulant` | Baseline Anticoagulant | integer | 0 or 1 | indicator | Baseline PS |

### Agents and supply

The treated codes are `semaglutide`, `tirzepatide`, `liraglutide`, `dulaglutide`, `exenatide`, `lixisenatide` and `albiglutide`. Active comparator codes are `phentermine`, `phentermine_topiramate`, `naltrexone_bupropion` and `orlistat`. Use `nonuse` for the contextual comparator.

Provide the first completed gap as a derived date from the permitted extract. For each dispensing day use the maximum valid supply, prioritizing a supply-end date difference of 1 through 365 days and otherwise valid days supplied. Carry forward the running maximum of fill date plus supply. A gap completes 59 days after this coverage boundary if the next fill is absent or later than the gap date. Censor at the first unknown-duration fill when it precedes the gap. The gap is a record-based measure.

## diagnoses.csv

Use eligible diagnosis days from the common study window. A single code at an unconfirmed site can change the primary composite date. Retain all eligible days, including those before the landmark and later confirmations through the administrative cutoff. Restrict ovarian and endometrial codes to women and breast codes to women aged at least 50 on the diagnosis date before passing this file. The program does not require birth dates.

| Variable | Description | Type | Coding | Unit | Analysis |
|---|---|---|---|---|---|
| `Row` | Link to cohort | integer | Existing token | none | All cancers |
| `Date` | Eligible code day | date | Required | day | Confirmation |
| `Site` | Cancer category | string | One value below | none | All cancers |

- `colorectal` denotes Colorectal.
- `pancreatic` denotes Pancreatic.
- `liver` denotes Primary liver.
- `gallbladder` denotes Gallbladder cancer.
- `esophageal_adenocarcinoma_proxy` denotes Esophageal adenocarcinoma proxy.
- `upper_stomach_proxy` denotes Gastric cancer (study proxy for gastric cardia).
- `kidney` denotes Kidney.
- `thyroid` denotes Thyroid.
- `multiple_myeloma` denotes Multiple myeloma.
- `meningioma` denotes Meningioma, including benign diagnoses.
- `endometrial` denotes Endometrial.
- `ovarian` denotes Ovarian.
- `postmenopausal_breast_age50_proxy` denotes Breast cancer in women aged 50 years or older.

## Supplied pairs and propensity scores

For `--frozen` supply two more files for each population suffix `all`, `female` and `male` in both folders. Scores must retain full precision and cover the entire baseline population for that fit. Matched-only files cannot establish the empirical overlap range. Preserve original pair order for bootstrap replay.

| File pattern | Variable | Type | Coding | Unit | Analysis |
|---|---|---|---|---|---|
| scores_POP.csv | Row | integer | Unique cohort token | none | PS diagnostics |
| scores_POP.csv | PS | number | Strictly between 0 and 1 | probability | Overlap and caliper checks |
| pairs_POP.csv | Treated | integer | Treated Row, used once | none | Baseline pair |
| pairs_POP.csv | Comparator | integer | Comparator Row, used once | none | Baseline pair |

No study file, token, example record from a patient or credential belongs in the repository.
