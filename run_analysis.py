"""Estimate cancer hazards and cumulative incidence in two matched cohort designs.

Run the analysis and draw all figures
    python run_analysis.py --input data --out results

Run the same workflow with generated example data
    python run_analysis.py --demo --out example

Each section starts with a cell marker. The entry point is main(), and
run_design() applies the analysis to one comparator at a time.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit
from scipy.stats import norm
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

log = logging.getLogger(__name__).info


# %% Study dates, matching parameters and resampling settings


@dataclass(frozen=True)
class Settings:
    study_start: str = "2015-01-01"
    index_end: str = "2025-06-29"
    cutoff: str = "2026-06-29"
    confirmation_days: int = 30
    chunk_size: int = 100000
    epochs: int = 6
    alphas: tuple[float, ...] = (1e-05, 0.0001, 0.001, 0.01)
    validation_modulus: int = 5
    trim_quantile: float = 0.01
    caliper_multiplier: float = 0.15
    minimum_pairs: int = 1000
    seed: int = 20260722
    bootstrap_seed: int = 20261122
    bootstrap_reps: int = 500
    simulation_seed: int = 7913
    simulation_n: int = 26000


# %% Run both comparisons


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Directory with the two analytic cohorts")
    source.add_argument("--demo", action="store_true", help="Use simulated records")
    parser.add_argument("--out", type=Path, required=True, help="New results directory")
    parser.add_argument(
        "--frozen",
        action="store_true",
        help="Use ordered baseline pairs and scores supplied with the cohorts",
    )
    parser.add_argument(
        "--skip-restrictions",
        action="store_true",
        help="Skip the product and diabetes sensitivity refits",
    )
    parser.add_argument("--no-plots", action="store_true", help="Write summary tables only")
    args = parser.parse_args()
    if args.frozen and not args.input:
        parser.error("--frozen requires --input")
    if args.input:
        for design in DESIGNS:
            for name in ("cohort.csv", "diagnoses.csv"):
                if not (args.input / design / name).is_file():
                    parser.error(f"Missing {design}/{name}")
    if args.out.exists():
        parser.error(
            "Choose a new --out directory. Use plot_figures.py to redraw existing results."
        )
    args.out.mkdir(parents=True, mode=0o700)
    settings = Settings()
    if args.demo:
        print("Using simulated example data.", flush=True)
    for design in DESIGNS:
        print(f"Analyzing {design}", flush=True)
        run_design(
            design,
            settings,
            args.out / design,
            args.input / design if args.input else None,
            args.frozen,
            not args.skip_restrictions,
        )
    metadata = {
        "synthetic": args.demo,
        "configuration": vars(settings),
        "pair_source": "supplied" if args.frozen else "refit",
        "restrictions": not args.skip_restrictions,
        "status": "analysis complete",
    }
    (args.out / "run.json").write_text(json.dumps(metadata, indent=2))
    if not args.no_plots:
        from plot_figures import plot_all

        plot_all(args.out)
    print(f"Results saved in {args.out}")


# %% Cohort fields and propensity score covariates


FEATURES = [
    "AgeAtIndex",
    "AgeAtIndexSquared",
    "BaselineBmiImputed",
    "BaselineBmiSquared",
    "BaselineBmiMissing",
    "LogDaysFromObesityDiagnosis",
    "IndexYearCentered",
    "IndexYearCenteredSquared",
    "IndexQ2",
    "IndexQ3",
    "IndexQ4",
    "SexFemale",
    "SexOtherUnknown",
    "RaceBlack",
    "RaceAsian",
    "RaceAmericanIndianAlaskaNative",
    "RaceNativeHawaiianPacificIslander",
    "RaceOtherUnknown",
    "Multiracial",
    "EthnicityHispanic",
    "EthnicityUnknown",
    "LogBaselineEncounterCount",
    "LogBaselineEncounterDays",
    "LogBaselineEncounterMonths",
    "LogBaselineHospitalAdmissionCount",
    "LogBaselineHospitalAdmissionDays",
    "BaselineSmoking",
    "BaselineAlcoholUse",
    "BaselineHypertension",
    "BaselineHyperlipidemia",
    "BaselineCardiovascularDx",
    "BaselineChronicKidneyDisease",
    "BaselineLiverDisease",
    "BaselinePancreatitis",
    "BaselineObstructiveSleepApnea",
    "BaselineGERD",
    "BaselinePCOS",
    "BaselineAsthma",
    "BaselineCOPD",
    "BaselineInflammatoryBowelDisease",
    "BaselineViralHepatitis",
    "BaselineNAFLD",
    "BaselineCirrhosis",
    "BaselineGallstoneDisease",
    "BaselinePrediabetes",
    "BaselineType1Diabetes",
    "HistoryBariatricSurgery",
    "HistoryFamilyMalignancy",
    "HistoryHysterectomy",
    "HistoryOophorectomy",
    "HistoryHIV",
    "HistoryTransplant",
    "BaselineVenousThromboembolism",
    "BaselineCancerScreening",
    "BaselineDepression",
    "BaselineAnxiety",
    "BaselineBipolarDisorder",
    "BaselinePsychosis",
    "BaselineMetformin",
    "BaselineInsulin",
    "BaselineSulfonylurea",
    "BaselineSGLT2Inhibitor",
    "BaselineDPP4Inhibitor",
    "BaselineStatin",
    "BaselineRaasInhibitor",
    "BaselineHormoneTherapy",
    "BaselineAspirin",
    "BaselineNSAID",
    "BaselinePPI",
    "BaselineSystemicCorticosteroid",
    "BaselineAntidepressant",
    "BaselineAntipsychotic",
    "BaselineOralContraceptive",
    "BaselineSERM",
    "BaselineAromataseInhibitor",
    "BaselineImmunosuppressant",
    "BaselineAnticoagulant",
]


# %% Medication definitions

BRANDS = {
    "semaglutide": ["Wegovy", "Ozempic", "Rybelsus"],
    "tirzepatide": ["Zepbound", "Mounjaro"],
    "liraglutide": ["Saxenda", "Victoza", "Xultophy"],
    "dulaglutide": ["Trulicity"],
    "exenatide": ["Byetta", "Bydureon"],
    "lixisenatide": ["Adlyxin", "Soliqua"],
    "albiglutide": ["Tanzeum"],
    "phentermine": ["Adipex", "Lomaira", "Suprenza", "Ionamin"],
    "phentermine_topiramate": ["Qsymia"],
    "naltrexone_bupropion": ["Contrave"],
    "orlistat": ["Xenical", "Alli"],
}

GLP = list(BRANDS)[:7]

AOM = list(BRANDS)[7:]

BRAND_PATTERNS = {
    mol: [(re.compile(r"\b" + brand + r"\b", re.IGNORECASE), brand) for brand in brands]
    for mol, brands in BRANDS.items()
}

GENERIC = "Ingredient name only"

INSULINS = {"liraglutide": "degludec", "lixisenatide": "glargine"}


def product(subclass, raw_name):
    name = " ".join(str(raw_name).lower().split())
    matches = [brand for rx, brand in BRAND_PATTERNS[subclass] if rx.search(name)]
    if len(matches) == 1:
        return matches[0]
    if not name:
        return "Missing index product name"
    insulin = INSULINS.get(subclass)
    if insulin and "insulin" in name and insulin in name and subclass in name:
        return f"Insulin {insulin}/{subclass}, ingredient names only"
    ingredients = subclass.split("_")
    if (
        not matches
        and all(re.search(r"\b" + x + r"\b", name) for x in ingredients)
        and any(name.startswith(x) for x in ingredients)
        and not re.search(r"\b(insulin|compound(?:ed|ing)?|cyanocobalamin|pyridoxine)\b", name)
    ):
        return GENERIC
    # Keep unexpected product descriptions separate so they can be reviewed.
    return "Other recorded product"


DIABETES_FIELDS = (
    "BaselineType1Diabetes",
    "BaselineInsulin",
    "BaselineSulfonylurea",
    "BaselineDPP4Inhibitor",
    "BaselineSGLT2Inhibitor",
)

COMBOS = {
    "QSYMIA": "phentermine_topiramate",
    "CONTRAVE": "naltrexone_bupropion",
}

STRICT_BRANDS = {
    "WEGOVY": "semaglutide",
    "SAXENDA": "liraglutide",
    "ZEPBOUND": "tirzepatide",
}


# %% Cancer definitions and component event counts

SITES = {
    "colorectal": "Colorectal",
    "pancreatic": "Pancreatic",
    "liver": "Primary liver",
    "gallbladder": "Gallbladder cancer",
    "esophageal_adenocarcinoma_proxy": "Esophageal adenocarcinoma proxy",
    "upper_stomach_proxy": "Gastric cancer (study proxy for gastric cardia)",
    "kidney": "Kidney",
    "thyroid": "Thyroid",
    "multiple_myeloma": "Multiple myeloma",
    "meningioma": "Meningioma, including benign diagnoses",
    "endometrial": "Endometrial",
    "ovarian": "Ovarian",
    "postmenopausal_breast_age50_proxy": "Breast cancer in women aged 50 years or older",
}

TIED = "Multiple confirmed sites on the assigned date"

LATER = "Earliest confirmed site later than the assigned date"

TOTAL = "All primary composite events"

BREAST = "postmenopausal_breast_age50_proxy"


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def count_sites(sites, arm, landmark, end, old, confirmed, event, null_day):
    # The old-date composite decides who is a primary case. The later
    # confirmed-site date is used solely to audit and describe components.
    primary = (old != null_day) & (old > landmark) & (old <= end)
    check(
        np.array_equal(primary, event),
        "Patient-level event dates disagree with the publication frame",
    )
    pos = sites.pos.to_numpy()
    day = sites.day.to_numpy()
    derived = np.full(len(arm), null_day, dtype=np.int32)
    np.minimum.at(derived, pos, day)
    check(
        np.array_equal(derived, confirmed),
        "Earliest confirmed component dates do not reproduce the source composite",
    )
    check(
        np.array_equal(old != null_day, confirmed != null_day) and np.all(old <= confirmed),
        "Inconsistent dates for confirmed composite cases",
    )

    inside = (day > landmark[pos]) & (day <= end[pos])
    check(
        primary[pos[inside]].all(),
        "Confirmed component in follow-up without an original primary event",
    )
    same_day = inside & (day == old[pos])
    matches = np.bincount(pos[same_day], minlength=len(arm))
    unique = same_day & (matches[pos] == 1)
    tied = primary & (matches >= 2)
    later = primary & (matches == 0)
    check(
        np.array_equal(later, primary & (confirmed > old)),
        "Unexplained unmatched primary event date",
    )

    result = {}
    for treatment in (1, 0):
        persons = arm == treatment
        site_arm = persons[pos]
        any_counts = sites.loc[inside & site_arm, "site"].value_counts()
        unique_counts = sites.loc[unique & site_arm, "site"].value_counts()
        by_site = {s: (int(any_counts.get(s, 0)), int(unique_counts.get(s, 0))) for s in SITES}
        tied_n, later_n, total = (
            int(np.count_nonzero(x & persons)) for x in (tied, later, primary)
        )
        check(
            sum(n for _, n in by_site.values()) + tied_n + later_n == total,
            "The disjoint first-event categories do not sum to the arm total",
        )
        result[treatment] = {
            **by_site,
            TIED: (None, tied_n),
            LATER: (None, later_n),
            TOTAL: (None, total),
        }
    return result


NINE_SITES = (
    "colorectal",
    "pancreatic",
    "liver",
    "gallbladder",
    "esophageal_adenocarcinoma_proxy",
    "upper_stomach_proxy",
    "endometrial",
    "ovarian",
    "multiple_myeloma",
)


# %% Cohort preparation and the two cancer event dates

DESIGNS = ("active_aom", "nonuser_benchmark")
SEXES = ("all", "female", "male")
FEMALE_SITES = {"endometrial", "ovarian", BREAST}
WINDOWS = (0, 6, 12, 24, 36, 48, 60, 72)
DATE_FIELDS = (
    "Index",
    "RegistryEnd",
    "Death",
    "Skin",
    "Gallstones",
    "SkinHistory",
    "Cholecystectomy",
    "FirstUse",
    "FirstFill",
    "UnknownSupply",
    "Gap60",
)
BASE = [
    "Row",
    "FoldKey",
    "Treatment",
    "Agent",
    "Product",
    "HbA1cMax",
    "Encounters",
    "Admissions",
    "RegistrySample",
    "IndexSupply",
    *DATE_FIELDS,
    *[f"BMI{i}" for i in WINDOWS],
]
NUMERIC = set(FEATURES[:8]) | {x for x in FEATURES if x.startswith("Log")}
FLAGS = [c for c in FEATURES if c not in NUMERIC]


def load_folder(folder: Path):
    names = set(pd.read_csv(folder / "cohort.csv", nrows=0).columns)
    expected = set(BASE + FEATURES)
    check(not expected - names, "Missing columns: " + ", ".join(sorted(expected - names)))
    types = {c: "float32" for c in FEATURES}
    types.update(Row="int64", FoldKey="int64", Product="string", Agent="string")
    d = pd.read_csv(folder / "cohort.csv", usecols=BASE + FEATURES, dtype=types)
    codes = pd.read_csv(
        folder / "diagnoses.csv", usecols=["Row", "Site", "Date"], dtype={"Row": "int64"}
    )
    return d, codes


def as_days(s, required=False):
    d = pd.to_datetime(s, format="%Y-%m-%d", errors="raise")
    check(not required or d.notna().all(), "Required date missing")
    check(d.isna().equals(s.isna()), "Invalid date")
    return to_day(d)


def prepare(d, codes, design, cfg):
    check(design in DESIGNS, "Unexpected design")
    check(
        len(d) > 0 and d.Row.is_unique and d.FoldKey.is_unique,
        "Duplicate or absent rows within design",
    )
    for col in ["Row", "FoldKey"]:
        check(
            pd.api.types.is_integer_dtype(d[col]) and not d[col].isna().any(),
            "Expected integer tokens",
        )
    for col in ["Treatment", "RegistrySample", *FLAGS]:
        check(d[col].isin([0, 1]).all(), f"Invalid binary field {col}")
    check((d.SexFemale + d.SexOtherUnknown <= 1).all(), "Conflicting sex indicators")
    for col in NUMERIC:
        check(np.isfinite(d[col]).all(), f"Nonfinite {col}")
    check(d.AgeAtIndex.ge(18).all(), "Input contains a row outside adult eligibility")
    check(d.HbA1cMax.dropna().between(3, 20).all(), "Invalid HbA1c")
    for col in ["Encounters", "Admissions"]:
        check((d[col].ge(0) & d[col].mod(1).eq(0)).all(), "Invalid utilization count")
    for m in WINDOWS:
        check(d[f"BMI{m}"].dropna().between(10, 100).all(), "Invalid measured BMI")
    check(d.IndexSupply.dropna().between(1, 365).all(), "Invalid index supply")
    treated = d.Treatment.eq(1)
    check(0 < treated.sum() < len(d), "Both arms required")
    check(d.loc[treated, "Agent"].isin(GLP).all(), "Invalid treated agent")
    check(
        d.loc[~treated, "Agent"].isin(AOM if design == DESIGNS[0] else ["nonuse"]).all(),
        "Invalid comparator",
    )
    d["Product"] = d.Product.fillna("").astype(str)
    d["Agent"] = d.Agent.astype("category")
    for c in DATE_FIELDS:
        d[c] = as_days(d[c], c in {"Index", "RegistryEnd"})
    start, last, cut = to_day([cfg.study_start, cfg.index_end, cfg.cutoff])
    check(d.Index.between(start, last).all(), "Index outside study period")
    check(
        (d.RegistryEnd >= d.Index).all() and (d.Death >= d.Index).all(),
        "Follow-up precedes index",
    )
    check((d.FirstUse[~treated] > d.Index[~treated]).all(), "Comparator started by index")
    d["Stop"] = np.minimum(d.RegistryEnd, cut)
    d["End"] = np.minimum(d.Stop, d.Death)
    dates = pd.to_datetime(d.Index, unit="D")
    d["Year"] = dates.dt.year
    d["Stratum"] = 10 * dates.dt.year + dates.dt.quarter
    check(
        ((d.BaselineBmiMissing == 0) | (d.BaselineBmiImputed == 35)).all(),
        "Missing model BMI must use the frozen value 35",
    )
    for col, expected in {
        "AgeAtIndexSquared": d.AgeAtIndex**2,
        "BaselineBmiSquared": d.BaselineBmiImputed**2,
        "IndexYearCentered": d.Year - 2020,
        "IndexYearCenteredSquared": (d.Year - 2020) ** 2,
        "LogBaselineEncounterCount": np.log1p(d.Encounters),
        "LogBaselineHospitalAdmissionCount": np.log1p(d.Admissions),
    }.items():
        check(np.allclose(d[col], expected, rtol=1e-5, atol=1e-6), f"Inconsistent {col}")
    for q in (2, 3, 4):
        check(np.array_equal(d[f"IndexQ{q}"], dates.dt.quarter.eq(q)), "Inconsistent quarter")
    check(codes.Site.isin(SITES).all(), "Unknown site, check site dictionary")
    pos = pd.Index(d.Row).get_indexer(codes.Row)
    check((pos >= 0).all(), "Unknown diagnosis token")
    check(
        (d.SexFemale.to_numpy()[pos[codes.Site.isin(FEMALE_SITES)]] == 1).all(),
        "Female-specific code outside eligible sex",
    )
    dx = as_days(codes.Date, True)
    use = (dx >= start) & (dx <= cut)
    records = pd.DataFrame(
        {"pos": pos[use], "site": codes.Site.to_numpy()[use], "day": dx[use]}
    )
    primary, sensitivity, sites = confirm(records, len(d), cfg.confirmation_days)
    d["Primary"] = primary
    d["Confirmed"] = sensitivity
    return d, sites


def confirm(records, n, days=30):
    """Search all eligible code days through the common cutoff, including later confirmations."""
    groups = records.groupby(["pos", "site"], sort=False).day.agg(["min", "max"]).reset_index()
    sites = groups.loc[groups["max"] - groups["min"] >= days, ["pos", "site", "min"]].rename(
        columns={"min": "day"}
    )
    primary = np.full(n, NULL_DAY, np.int32)
    confirmed = primary.copy()
    np.minimum.at(primary, groups.pos.to_numpy(np.int64), groups["min"].to_numpy(np.int32))
    np.minimum.at(confirmed, sites.pos.to_numpy(np.int64), sites.day.to_numpy(np.int32))
    primary[confirmed == NULL_DAY] = NULL_DAY
    return primary, confirmed, sites.reset_index(drop=True)


def subset(d, sites, mask):
    sel = np.flatnonzero(mask)
    ix = np.full(len(d), -1, np.int64)
    ix[sel] = np.arange(len(sel))
    mapped = sites.assign(pos=ix[sites.pos.to_numpy(np.int64)])
    return d.iloc[sel].reset_index(drop=True), mapped.loc[mapped.pos >= 0].reset_index(
        drop=True
    )


def followup(d, sites):
    events = {
        s: (g.pos.to_numpy(np.int64), g.day.to_numpy(np.int32))
        for s, g in sites.groupby("site")
    }
    return FollowupData(d.Index.to_numpy(), d.Stop.to_numpy(), d.Death.to_numpy(), events)


# %% Propensity scores, matching and covariate balance


def slices(n: int, chunk_size: int) -> Iterable[slice]:
    for start in range(0, n, chunk_size):
        yield slice(start, min(start + chunk_size, n))


@dataclass
class DesignData:
    n: int
    feature_names: tuple[str, ...]
    x: np.memmap
    cohort_row_id: np.memmap
    fold_key: np.memmap
    treatment: np.memmap
    stratum: np.memmap


def analysis_features(sex: str) -> tuple[str, ...]:
    if sex == "all":
        return tuple(FEATURES)
    # Sex is fixed by design in a sex-stratified analysis, so the two sex
    # indicators are omitted from that stratum's newly estimated PS model.
    return tuple(x for x in FEATURES if x not in {"SexFemale", "SexOtherUnknown"})


def allocate_design(
    work_dir: Path,
    n: int,
    feature_names: Sequence[str] = FEATURES,
) -> DesignData:
    work_dir.mkdir(parents=True, exist_ok=True)
    names = tuple(feature_names)
    return DesignData(
        n=n,
        feature_names=names,
        x=np.memmap(
            work_dir / "features.float32.dat", dtype="float32", mode="w+", shape=(n, len(names))
        ),
        cohort_row_id=np.memmap(
            work_dir / "cohort_row_id.int64.dat", dtype="int64", mode="w+", shape=n
        ),
        fold_key=np.memmap(work_dir / "fold_key.int64.dat", dtype="int64", mode="w+", shape=n),
        treatment=np.memmap(
            work_dir / "treatment.uint8.dat", dtype="uint8", mode="w+", shape=n
        ),
        stratum=np.memmap(work_dir / "stratum.int32.dat", dtype="int32", mode="w+", shape=n),
    )


def fit_standardization(
    data: DesignData,
    mask: np.ndarray,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return streaming feature means and SDs without retaining sklearn state.

    Chunk-level means and centered sums of squares are merged with the parallel
    variance formula.  Passing plain arrays to training and prediction avoids
    estimator-state/version issues after a long streaming fit.
    """
    count = 0
    mean = np.zeros(len(data.feature_names), dtype=np.float64)
    m2 = np.zeros(len(data.feature_names), dtype=np.float64)
    for slc in slices(data.n, chunk_size):
        local = mask[slc]
        if local.any():
            raw = np.asarray(data.x[slc][local], dtype=np.float64)
            chunk_count = raw.shape[0]
            chunk_mean = np.mean(raw, axis=0)
            centered = raw - chunk_mean
            chunk_m2 = np.sum(centered * centered, axis=0)
            if count == 0:
                mean = chunk_mean
                m2 = chunk_m2
                count = chunk_count
            else:
                total = count + chunk_count
                delta = chunk_mean - mean
                mean = mean + delta * (chunk_count / total)
                m2 = m2 + chunk_m2 + delta * delta * (count * chunk_count / total)
                count = total
    if count == 0:
        raise RuntimeError("Cannot standardize an empty PS training sample")
    variance = np.maximum(m2 / count, 0.0)
    scale = np.sqrt(variance)
    scale[~np.isfinite(scale) | (scale < 1e-12)] = 1.0
    if not np.isfinite(mean).all():
        raise RuntimeError("Non-finite feature mean during PS standardization")
    return mean, scale


def standardize(raw: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (np.asarray(raw, dtype=np.float64) - mean) / scale


def deterministic_hash_fold(fold_key: np.ndarray, modulus: int) -> np.ndarray:
    """Assign stable folds after mixing every bit of FoldKey.

    A direct ``FoldKey % modulus`` split is invalid when an upstream
    pilot was itself selected by a modulo rule (for example modulus 20 followed
    by validation modulus 5): every retained row can land in validation.  This
    SplitMix64 finalizer creates an independent deterministic fold assignment.
    Unsigned overflow is intentional arithmetic modulo 2**64.
    """
    z = np.asarray(fold_key, dtype=np.uint64).copy()
    with np.errstate(over="ignore"):
        z = z + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return np.asarray(z % np.uint64(modulus), dtype=np.int64)


def new_ps_model(alpha: float, seed: int) -> SGDClassifier:
    return SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=float(alpha),
        fit_intercept=True,
        learning_rate="invscaling",
        eta0=0.01,
        power_t=0.25,
        average=True,
        random_state=seed,
    )


def train_streaming_model(
    data: DesignData,
    feature_mean: np.ndarray,
    feature_scale: np.ndarray,
    train_mask: np.ndarray,
    alpha: float,
    epochs: int,
    chunk_size: int,
    seed: int,
) -> SGDClassifier:
    model = new_ps_model(alpha, seed)
    rng = np.random.default_rng(seed)
    first = True
    for epoch in range(epochs):
        for slc in slices(data.n, chunk_size):
            local = train_mask[slc]
            if not local.any():
                continue
            raw = np.asarray(data.x[slc][local], dtype=np.float64)
            y = np.asarray(data.treatment[slc][local], dtype=np.uint8)
            order = rng.permutation(len(y))
            z = standardize(raw, feature_mean, feature_scale)[order]
            if first:
                model.partial_fit(z, y[order], classes=np.array([0, 1], dtype=np.uint8))
                first = False
            else:
                model.partial_fit(z, y[order])
        log(f"alpha={alpha:g}: optimizer epoch {epoch + 1}/{epochs}")
    return model


def predict_for_mask(
    data: DesignData,
    feature_mean: np.ndarray,
    feature_scale: np.ndarray,
    model: SGDClassifier,
    mask: np.ndarray,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    y_parts: list[np.ndarray] = []
    p_parts: list[np.ndarray] = []
    for slc in slices(data.n, chunk_size):
        local = mask[slc]
        if not local.any():
            continue
        z = standardize(data.x[slc][local], feature_mean, feature_scale)
        y_parts.append(np.asarray(data.treatment[slc][local], dtype=np.uint8))
        p_parts.append(model.predict_proba(z)[:, 1])
    return np.concatenate(y_parts), np.concatenate(p_parts)


def diagnostic_row(y: np.ndarray, p: np.ndarray, alpha: float) -> dict[str, float]:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    prevalence = float(np.mean(y))
    null_p = np.full(len(y), prevalence, dtype=np.float64)
    return {
        "alpha": float(alpha),
        "validation_n": len(y),
        "validation_prevalence": prevalence,
        "validation_auc": float(roc_auc_score(y, p)),
        "validation_log_loss": float(log_loss(y, p, labels=[0, 1])),
        "validation_null_log_loss": float(log_loss(y, null_p, labels=[0, 1])),
        "validation_brier": float(brier_score_loss(y, p)),
        "fraction_ps_below_0_001": float(np.mean(p < 0.001)),
        "fraction_ps_above_0_999": float(np.mean(p > 0.999)),
    }


def fit_propensity(
    data: DesignData,
    work_dir: Path,
    chunk_size: int,
    epochs: int,
    seed: int,
    alphas: Sequence[float],
    validation_modulus: int,
    calibrate: bool = False,
) -> tuple[np.memmap, dict[str, object], pd.DataFrame]:
    def fit_candidate(*args):
        model = train_streaming_model(*args)
        if calibrate:
            d, mu, scale, mask = args[:4]
            y, p = predict_for_mask(d, mu, scale, model, mask, chunk_size)
            shift = intercept_shift_for_prevalence(p, float(np.mean(y)))
            model.intercept_ = np.asarray(model.intercept_, dtype=np.float64) + shift
        return model

    fold_key = np.asarray(data.fold_key)
    validation = deterministic_hash_fold(fold_key, validation_modulus) == 0
    train = ~validation
    if train.sum() == 0:
        raise RuntimeError(
            "Deterministic PS training sample is empty after hash-fold assignment"
        )
    if validation.sum() < 1000 or np.unique(np.asarray(data.treatment)[validation]).size != 2:
        raise RuntimeError("Deterministic PS validation sample is too small")
    log(
        f"PS split: {int(train.sum()):,} training rows; "
        f"{int(validation.sum()):,} validation rows"
    )
    train_mean, train_scale = fit_standardization(data, train, chunk_size)
    diagnostics: list[dict[str, float]] = []
    for alpha in alphas:
        model = fit_candidate(
            data, train_mean, train_scale, train, alpha, epochs, chunk_size, seed
        )
        y_val, p_val = predict_for_mask(
            data, train_mean, train_scale, model, validation, chunk_size
        )
        diagnostics.append(diagnostic_row(y_val, p_val, alpha))
    diagnostic_table = pd.DataFrame(diagnostics).sort_values("validation_log_loss")
    valid = diagnostic_table[
        np.isfinite(diagnostic_table["validation_log_loss"])
        & (
            diagnostic_table["validation_log_loss"]
            < diagnostic_table["validation_null_log_loss"]
        )
    ]
    if valid.empty:
        raise RuntimeError(
            "Every candidate PS model failed holdout calibration QC; do not match"
        )
    selected_alpha = float(valid.iloc[0]["alpha"])
    log(f"Selected alpha={selected_alpha:g} by holdout log loss")

    all_mask = np.ones(data.n, dtype=bool)
    final_mean, final_scale = fit_standardization(data, all_mask, chunk_size)
    final_model = fit_candidate(
        data, final_mean, final_scale, all_mask, selected_alpha, epochs, chunk_size, seed
    )
    # Keep PS in float64. Near one, float32 would round a numerically clipped
    # value back to exactly 1.0 and create an infinite logit.
    ps = np.memmap(
        work_dir / "propensity.float64.dat", dtype="float64", mode="w+", shape=data.n
    )
    raw_low = raw_high = 0
    for slc in slices(data.n, chunk_size):
        z = standardize(data.x[slc], final_mean, final_scale)
        raw = final_model.predict_proba(z)[:, 1]
        raw_low += int(np.sum(raw < 1e-8))
        raw_high += int(np.sum(raw > 1 - 1e-8))
        ps[slc] = np.clip(raw, 1e-12, 1 - 1e-12)
    ps.flush()

    treatment = np.asarray(data.treatment)
    quantiles = {}
    for arm, label in ((0, "comparator"), (1, "glp1ra")):
        arm_ps = np.asarray(ps[treatment == arm], dtype=np.float64)
        quantiles[label] = {
            str(q): float(np.quantile(arm_ps, q))
            for q in (0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999)
        }
    summary = {
        "model": "streaming L2 logistic regression (SGD, averaged coefficients)",
        "feature_standardization": (
            "training-sample means and population SDs computed by streaming "
            "parallel moments; applied as explicit numeric arrays"
        ),
        "candidate_alphas": [float(x) for x in alphas],
        "selected_alpha": selected_alpha,
        "epochs": int(epochs),
        "validation_rule": (f"SplitMix64(FoldKey) modulo {validation_modulus} equals zero"),
        "raw_ps_below_1e_8": raw_low,
        "raw_ps_above_1_minus_1e_8": raw_high,
        "numerical_clip_only": [1e-12, 1 - 1e-12],
        "extreme_ps_management": (
            "holdout regularization selection + empirical overlap restriction for "
            "matching; numerical clipping is not the "
            "positivity remedy"
        ),
        "ps_quantiles_by_arm": quantiles,
        "coefficients_on_standardized_scale": {
            name: float(value) for name, value in zip(data.feature_names, final_model.coef_[0])
        },
    }
    return ps, summary, diagnostic_table


def overlap_region(
    ps: np.ndarray, treatment: np.ndarray, trim_quantile: float
) -> tuple[np.ndarray, dict[str, object]]:
    t = np.asarray(ps[treatment == 1], dtype=np.float64)
    c = np.asarray(ps[treatment == 0], dtype=np.float64)
    lower = max(float(np.quantile(t, trim_quantile)), float(np.quantile(c, trim_quantile)))
    upper = min(
        float(np.quantile(t, 1 - trim_quantile)), float(np.quantile(c, 1 - trim_quantile))
    )
    if lower >= upper:
        raise RuntimeError(f"No empirical overlap after {trim_quantile:g} tail restriction")
    eligible = (np.asarray(ps) >= lower) & (np.asarray(ps) <= upper)
    summary = {
        "trim_quantile_each_tail": trim_quantile,
        "overlap_lower": lower,
        "overlap_upper": upper,
        "glp1ra_before": int(np.sum(treatment == 1)),
        "comparator_before": int(np.sum(treatment == 0)),
        "glp1ra_excluded_nonoverlap": int(np.sum((treatment == 1) & ~eligible)),
        "comparator_excluded_nonoverlap": int(np.sum((treatment == 0) & ~eligible)),
        "glp1ra_in_overlap": int(np.sum((treatment == 1) & eligible)),
        "comparator_in_overlap": int(np.sum((treatment == 0) & eligible)),
    }
    return eligible, summary


class FenwickAvailability:
    def __init__(self, n: int):
        self.n = n
        self.tree = np.zeros(n + 1, dtype=np.int32)
        for i in range(1, n + 1):
            self.tree[i] = i & -i

    def prefix(self, count: int) -> int:
        total, i = 0, min(max(int(count), 0), self.n)
        while i:
            total += int(self.tree[i])
            i -= i & -i
        return total

    def remove(self, position: int) -> None:
        i = int(position) + 1
        while i <= self.n:
            self.tree[i] -= 1
            i += i & -i

    def kth(self, k: int) -> int:
        if k < 1 or k > self.prefix(self.n):
            raise IndexError("Fenwick order statistic out of range")
        idx, bit, remaining = 0, 1 << (self.n.bit_length() - 1), int(k)
        while bit:
            nxt = idx + bit
            if nxt <= self.n and int(self.tree[nxt]) < remaining:
                idx = nxt
                remaining -= int(self.tree[nxt])
            bit >>= 1
        return idx


def match_one_stratum_best_first(
    treated_idx: np.ndarray,
    control_idx: np.ndarray,
    score: np.ndarray,
    caliper: float,
    rng: np.random.Generator,
) -> tuple[list[int], list[int]]:
    if len(treated_idx) == 0 or len(control_idx) == 0:
        return [], []
    controls = control_idx[np.argsort(score[control_idx], kind="mergesort")]
    control_score = np.asarray(score[controls], dtype=np.float64)
    treated_score = np.asarray(score[treated_idx], dtype=np.float64)
    insertion = np.searchsorted(control_score, treated_score)
    left = np.maximum(insertion - 1, 0)
    right = np.minimum(insertion, len(controls) - 1)
    initial_distance = np.minimum(
        np.abs(treated_score - control_score[left]),
        np.abs(treated_score - control_score[right]),
    )
    # Closest-first targets the empirical overlap population: difficult extreme
    # treated patients are allowed to remain unmatched instead of consuming a
    # scarce control and worsening global balance.
    tie_break = rng.random(len(treated_idx))
    order = np.lexsort((tie_break, initial_distance))
    availability = FenwickAvailability(len(controls))
    remaining = len(controls)
    matched_t: list[int] = []
    matched_c: list[int] = []
    for ti in treated_idx[order]:
        value = float(score[ti])
        ins = int(np.searchsorted(control_score, value, side="left"))
        before = availability.prefix(ins)
        candidate_positions: list[int] = []
        if before:
            candidate_positions.append(availability.kth(before))
        if remaining > before:
            candidate_positions.append(availability.kth(before + 1))
        if not candidate_positions:
            break
        best = min(candidate_positions, key=lambda j: (abs(control_score[j] - value), j))
        if abs(float(control_score[best]) - value) <= caliper:
            availability.remove(best)
            remaining -= 1
            matched_t.append(int(ti))
            matched_c.append(int(controls[best]))
    return matched_t, matched_c


def perform_matching(
    data: DesignData,
    ps: np.ndarray,
    eligible: np.ndarray,
    caliper_multiplier: float,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    treatment = np.asarray(data.treatment)
    p = np.asarray(ps, dtype=np.float64)
    logit_ps = np.log(p / (1 - p))
    sd_t = float(np.std(logit_ps[eligible & (treatment == 1)], ddof=1))
    sd_c = float(np.std(logit_ps[eligible & (treatment == 0)], ddof=1))
    pooled_sd = math.sqrt((sd_t * sd_t + sd_c * sd_c) / 2)
    caliper = float(caliper_multiplier * pooled_sd)
    if not math.isfinite(caliper) or caliper <= 0:
        raise RuntimeError("Invalid logit-PS caliper")

    treated = np.flatnonzero(eligible & (treatment == 1))
    controls = np.flatnonzero(eligible & (treatment == 0))
    t_order = np.argsort(np.asarray(data.stratum[treated]), kind="mergesort")
    c_order = np.argsort(np.asarray(data.stratum[controls]), kind="mergesort")
    treated, controls = treated[t_order], controls[c_order]
    t_s, t_start = np.unique(np.asarray(data.stratum[treated]), return_index=True)
    c_s, c_start = np.unique(np.asarray(data.stratum[controls]), return_index=True)
    t_end, c_end = np.r_[t_start[1:], len(treated)], np.r_[c_start[1:], len(controls)]
    t_map = {int(s): (int(a), int(b)) for s, a, b in zip(t_s, t_start, t_end)}
    c_map = {int(s): (int(a), int(b)) for s, a, b in zip(c_s, c_start, c_end)}
    rng = np.random.default_rng(seed)
    mt: list[int] = []
    mc: list[int] = []
    for stratum in sorted(set(t_map).intersection(c_map)):
        ta, tb = t_map[stratum]
        ca, cb = c_map[stratum]
        a, b = match_one_stratum_best_first(
            treated[ta:tb], controls[ca:cb], logit_ps, caliper, rng
        )
        mt.extend(a)
        mc.extend(b)
        log(f"Matched stratum {stratum}: {len(a):,} pairs")
    t_idx, c_idx = np.asarray(mt, np.int64), np.asarray(mc, np.int64)
    if len(np.unique(c_idx)) != len(c_idx):
        raise RuntimeError("Comparator reuse detected in no-replacement matching")
    pairs = pd.DataFrame(
        {
            "PairId": np.arange(1, len(t_idx) + 1, dtype=np.int64),
            "ExactMatchStratum": np.asarray(data.stratum[t_idx], np.int32),
            "TreatedSourceRow": t_idx,
            "ComparatorSourceRow": c_idx,
            "TreatedPS": p[t_idx].astype(np.float32),
            "ComparatorPS": p[c_idx].astype(np.float32),
            "AbsoluteLogitPSDifference": np.abs(logit_ps[t_idx] - logit_ps[c_idx]).astype(
                np.float32
            ),
        }
    )
    return pairs, {
        "matching": "1:1 nearest-neighbour on logit PS; exact year-quarter; without replacement; closest-first greedy",
        "caliper_multiplier": caliper_multiplier,
        "pooled_sd_logit_ps_in_overlap": pooled_sd,
        "caliper_logit_ps": caliper,
        "matched_pairs": len(pairs),
        "glp1ra_unmatched_within_overlap": int(len(treated) - len(pairs)),
        "comparator_unmatched_within_overlap": int(len(controls) - len(pairs)),
    }


def weighted_feature_moments(
    data: DesignData,
    weights: np.ndarray,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return weighted mean, population variance and effective sample size."""
    sum_w = 0.0
    sum_w2 = 0.0
    sum_x = np.zeros(len(data.feature_names), dtype=np.float64)
    sum_x2 = np.zeros(len(data.feature_names), dtype=np.float64)
    for slc in slices(data.n, chunk_size):
        w = np.asarray(weights[slc], dtype=np.float64)
        keep = np.isfinite(w) & (w > 0)
        if not keep.any():
            continue
        w = w[keep]
        x = np.asarray(data.x[slc][keep], dtype=np.float64)
        sum_w += float(w.sum())
        sum_w2 += float(np.dot(w, w))
        sum_x += np.sum(x * w[:, None], axis=0)
        sum_x2 += np.sum(x * x * w[:, None], axis=0)
    if sum_w <= 0:
        raise RuntimeError("No positive weights available for balance calculation")
    mean = sum_x / sum_w
    variance = np.maximum(sum_x2 / sum_w - mean * mean, 0.0)
    ess = sum_w * sum_w / sum_w2 if sum_w2 > 0 else 0.0
    return mean, variance, float(ess)


def smd_from_moments(
    mean_t: np.ndarray,
    var_t: np.ndarray,
    mean_c: np.ndarray,
    var_c: np.ndarray,
) -> np.ndarray:
    denominator = np.sqrt((var_t + var_c) / 2.0)
    out = np.zeros_like(denominator)
    valid = denominator > 1e-12
    out[valid] = (mean_t[valid] - mean_c[valid]) / denominator[valid]
    # A constant feature carries no imbalance information even if its recorded
    # value differs only by floating-point roundoff.
    out[~valid] = 0.0
    return out


def arm_balance(
    data: DesignData,
    base_weights: np.ndarray,
    chunk_size: int,
) -> tuple[np.ndarray, float, float]:
    treatment = np.asarray(data.treatment)
    wt = np.asarray(base_weights, dtype=np.float64) * (treatment == 1)
    wc = np.asarray(base_weights, dtype=np.float64) * (treatment == 0)
    mt, vt, ess_t = weighted_feature_moments(data, wt, chunk_size)
    mc, vc, ess_c = weighted_feature_moments(data, wc, chunk_size)
    return smd_from_moments(mt, vt, mc, vc), ess_t, ess_c


def matching_weights(data: DesignData, pairs: pd.DataFrame) -> np.ndarray:
    weights = np.zeros(data.n, dtype=np.float32)
    weights[pairs["TreatedSourceRow"].to_numpy(np.int64)] = 1.0
    weights[pairs["ComparatorSourceRow"].to_numpy(np.int64)] = 1.0
    return weights


def intercept_shift_for_prevalence(probabilities, observed_prevalence):
    """Train-only calibration-in-the-large. No outcomes beyond treatment labels.

    Return a constant additive correction to logit(PS) so that average fitted
    treatment probability equals the observed treatment prevalence in the
    training portion.  A constant logit shift preserves PS ranking and all
    logit-score pairwise distances used for matching.
    """
    from scipy.special import expit, logit

    p = np.asarray(probabilities, dtype=np.float64)
    if p.size == 0 or not np.isfinite(p).all():
        raise RuntimeError("Invalid PS training probabilities")
    rate = float(observed_prevalence)
    if not 0.0 < rate < 1.0:
        raise RuntimeError("Both arms must be represented in PS training")
    logits = logit(np.clip(p, 1e-12, 1.0 - 1e-12))
    lo, hi = -70.0, 70.0
    for _ in range(65):
        mid = (lo + hi) / 2.0
        if np.mean(expit(logits + mid)) < rate:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


# %% Landmark eligibility and follow-up

OVERALL_SITE = "overall_obesity_associated_cancer"

LAGS = (0, 6, 12)

HORIZONS = (3.0, 5.0, 10.0)


@dataclass
class FollowupData:
    index_day: np.memmap
    observation_end_day: np.memmap
    death_day: np.memmap
    cancer_events: dict[str, tuple[np.ndarray, np.ndarray]]


NULL_DAY = np.iinfo(np.int32).max

EPOCH = np.datetime64("1970-01-01", "D")


def to_day(values: Sequence[object]) -> np.ndarray:
    dates = pd.to_datetime(pd.Series(values), errors="coerce").to_numpy(dtype="datetime64[D]")
    out = np.full(len(dates), NULL_DAY, dtype=np.int32)
    valid = ~np.isnat(dates)
    out[valid] = (dates[valid] - EPOCH).astype(np.int64).astype(np.int32)
    return out


def add_months_to_days(day: np.ndarray, months: int) -> np.ndarray:
    """Vectorized calendar-month addition, including month ends."""
    day = np.asarray(day, dtype=np.int32)
    out = np.full(len(day), NULL_DAY, dtype=np.int32)
    valid = day != NULL_DAY
    if not valid.any():
        return out
    source = EPOCH + day[valid].astype("timedelta64[D]")
    source_month = source.astype("datetime64[M]")
    day_of_month_zero = (source - source_month).astype(np.int64)
    target_month = source_month + np.timedelta64(int(months), "M")
    next_month = target_month + np.timedelta64(1, "M")
    last_day_zero = (
        next_month.astype("datetime64[D]") - target_month.astype("datetime64[D]")
    ).astype(np.int64) - 1
    target = target_month.astype("datetime64[D]") + np.minimum(
        day_of_month_zero, last_day_zero
    ).astype("timedelta64[D]")
    out[valid] = (target - EPOCH).astype(np.int64).astype(np.int32)
    return out


def dense_event_days(followup: FollowupData, site: str, n: int) -> np.ndarray:
    out = np.full(n, NULL_DAY, dtype=np.int32)
    if site in followup.cancer_events:
        rows, days = followup.cancer_events[site]
        out[rows] = days
    return out


def classify_followup(
    source_rows: np.ndarray,
    treatment: np.ndarray,
    base_weight: np.ndarray,
    cluster: np.ndarray,
    followup: FollowupData,
    cancer_day: np.ndarray,
    lag_months: int,
) -> pd.DataFrame:
    rows = np.asarray(source_rows, dtype=np.int64)
    arm = np.asarray(treatment[rows], dtype=np.uint8)
    weight = np.asarray(base_weight[rows], dtype=np.float64)
    index = np.asarray(followup.index_day[rows], dtype=np.int32)
    risk_start = add_months_to_days(index, lag_months)
    observation_end = np.asarray(followup.observation_end_day[rows], dtype=np.int32)
    death = np.asarray(followup.death_day[rows], dtype=np.int32)
    cancer = np.asarray(cancer_day[rows], dtype=np.int32)
    eligible = (
        (weight > 0)
        & (observation_end > risk_start)
        & ((death == NULL_DAY) | (death > risk_start))
        & ((cancer == NULL_DAY) | (cancer > risk_start))
    )
    rows = rows[eligible]
    arm = arm[eligible]
    weight = weight[eligible]
    risk_start = risk_start[eligible]
    observation_end = observation_end[eligible]
    death = death[eligible]
    cancer = cancer[eligible]
    cluster = np.asarray(cluster)[eligible]
    cancer_event = (
        (cancer != NULL_DAY)
        & (cancer <= observation_end)
        & ((death == NULL_DAY) | (cancer <= death))
    )
    death_event = (
        ~cancer_event
        & (death != NULL_DAY)
        & (death <= observation_end)
        & ((cancer == NULL_DAY) | (death < cancer))
    )
    end = observation_end.copy()
    end[cancer_event] = cancer[cancer_event]
    end[death_event] = death[death_event]
    time_days = np.maximum(end.astype(np.int64) - risk_start.astype(np.int64), 1)
    return pd.DataFrame(
        {
            "SourceRow": rows,
            "Treatment": arm,
            "Weight": weight,
            "Cluster": cluster,
            "TimeDays": time_days.astype(np.float64),
            "CancerEvent": cancer_event.astype(np.uint8),
            "DeathEvent": death_event.astype(np.uint8),
            "EventType": np.where(cancer_event, 1, np.where(death_event, 2, 0)).astype(
                np.uint8
            ),
        }
    )


def matched_followup(
    pairs: pd.DataFrame,
    data: DesignData,
    followup: FollowupData,
    cancer_day: np.ndarray,
    lag_months: int,
) -> pd.DataFrame:
    t = pairs["TreatedSourceRow"].to_numpy(np.int64)
    c = pairs["ComparatorSourceRow"].to_numpy(np.int64)
    pair_id = pairs["PairId"].to_numpy(np.int64)
    all_rows = np.r_[t, c]
    all_clusters = np.r_[pair_id, pair_id]
    frame = classify_followup(
        all_rows,
        np.asarray(data.treatment),
        np.ones(data.n, dtype=np.float32),
        all_clusters,
        followup,
        cancer_day,
        lag_months,
    )
    counts = frame.groupby("Cluster").size()
    complete = counts[counts.eq(2)].index
    frame = frame[frame["Cluster"].isin(complete)].copy()
    if not frame.empty and not frame.groupby("Cluster")["Treatment"].nunique().eq(2).all():
        raise RuntimeError("Landmarked matched set lost its one-treated/one-control structure")
    return frame


# %% Cause-specific Cox regression and cumulative incidence


def weighted_cox_binary(
    time: np.ndarray,
    event: np.ndarray,
    treatment: np.ndarray,
    weight: np.ndarray,
    cluster: np.ndarray,
    clusters_are_unique: bool = False,
) -> dict[str, float | str]:
    """Breslow weighted Cox model with one binary covariate and sandwich SE.

    The implementation is O(n log n), unlike a risk-set loop over every event,
    and therefore remains usable for the multi-million-row weighting analyses.
    """
    time = np.asarray(time, dtype=np.float64)
    event = np.asarray(event, dtype=np.uint8)
    x = np.asarray(treatment, dtype=np.uint8)
    w = np.asarray(weight, dtype=np.float64)
    cluster = np.asarray(cluster)
    keep = np.isfinite(time) & (time > 0) & np.isfinite(w) & (w > 0)
    time, event, x, w, cluster = time[keep], event[keep], x[keep], w[keep], cluster[keep]
    if len(time) == 0:
        return {"status": "no_followup"}
    events_by_arm = [int(np.sum(event[x == arm])) for arm in (0, 1)]
    if min(events_by_arm) == 0:
        return {"status": "events_missing_one_arm"}
    order = np.argsort(time, kind="mergesort")
    time, event, x, w, cluster = time[order], event[order], x[order], w[order], cluster[order]
    event_times = np.unique(time[event == 1])
    risk_start = np.searchsorted(time, event_times, side="left")
    event_left = np.searchsorted(time, event_times, side="left")
    event_right = np.searchsorted(time, event_times, side="right")
    fail_w = np.empty(len(event_times), dtype=np.float64)
    fail_wx = np.empty(len(event_times), dtype=np.float64)
    for j, (a, b) in enumerate(zip(event_left, event_right)):
        local = event[a:b] == 1
        fail_w[j] = np.sum(w[a:b][local])
        fail_wx[j] = np.sum(w[a:b][local] * x[a:b][local])

    def components(beta: float):
        expbx = np.exp(np.clip(beta * x, -40, 40))
        rw = w * expbx
        risk0 = np.cumsum(rw[::-1])[::-1][risk_start]
        risk1 = np.cumsum((rw * x)[::-1])[::-1][risk_start]
        mean = risk1 / risk0
        score = float(np.sum(fail_wx - fail_w * mean))
        info = float(np.sum(fail_w * mean * (1.0 - mean)))
        return score, info, mean, risk0

    beta = 0.0
    for _ in range(60):
        score, info, _, _ = components(beta)
        if not np.isfinite(info) or info <= 1e-12:
            return {"status": "singular"}
        step = float(np.clip(score / info, -2.0, 2.0))
        beta += step
        if abs(step) < 1e-9:
            break
    score, info, mean, risk0 = components(beta)
    model_se = math.sqrt(1.0 / info)

    # Individual score residuals. For binary x, the risk contribution can be
    # evaluated through two cumulative event-hazard arrays.
    a0_increment = fail_w * (-mean) / risk0
    a1_increment = fail_w * (1.0 - mean) / risk0
    cum_a0 = np.cumsum(a0_increment)
    cum_a1 = np.cumsum(a1_increment)
    last_event = np.searchsorted(event_times, time, side="right") - 1
    expected = np.zeros(len(time), dtype=np.float64)
    valid = last_event >= 0
    valid0 = valid & (x == 0)
    valid1 = valid & (x == 1)
    expected[valid0] = w[valid0] * cum_a0[last_event[valid0]]
    expected[valid1] = w[valid1] * math.exp(beta) * cum_a1[last_event[valid1]]
    fail_mean = np.zeros(len(time), dtype=np.float64)
    fail_rows = event == 1
    fail_pos = np.searchsorted(event_times, time[fail_rows])
    fail_mean[fail_rows] = w[fail_rows] * (x[fail_rows] - mean[fail_pos])
    score_residual = fail_mean - expected
    if clusters_are_unique:
        cluster_score = score_residual
    else:
        _, inverse = np.unique(cluster, return_inverse=True)
        cluster_score = np.bincount(inverse, weights=score_residual)
    meat = float(np.dot(cluster_score, cluster_score))
    robust_se = math.sqrt(max(meat / (info * info), 0.0))
    # Small-sample correction is negligible for millions of individuals but
    # protects pilot analyses with few clusters.
    g = len(cluster_score)
    if g > 1:
        robust_se *= math.sqrt(g / (g - 1))
    se = robust_se if robust_se > 0 and np.isfinite(robust_se) else model_se
    z = beta / se
    p_value = float(2 * stats.norm.sf(abs(z)))
    lo, hi = beta - 1.95996398454 * se, beta + 1.95996398454 * se

    schoenfeld = x[fail_rows].astype(float) - mean[fail_pos]
    event_log_time = np.log(np.maximum(time[fail_rows], 1.0))
    if len(schoenfeld) >= 10 and np.std(schoenfeld) > 0 and np.std(event_log_time) > 0:
        ph_r, ph_p = stats.spearmanr(schoenfeld, event_log_time)
    else:
        ph_r, ph_p = np.nan, np.nan
    return {
        "status": "ok",
        "log_hr": float(beta),
        "hr": float(math.exp(np.clip(beta, -40, 40))),
        "model_se": float(model_se),
        "robust_se": float(se),
        "ci_lower": float(math.exp(np.clip(lo, -40, 40))),
        "ci_upper": float(math.exp(np.clip(hi, -40, 40))),
        "p_value": p_value,
        "ph_schoenfeld_spearman_r": float(ph_r),
        "ph_test_p": float(ph_p),
    }


def weighted_cif_at_horizons(
    frame: pd.DataFrame,
    horizons_years: Sequence[float] = HORIZONS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Weighted KM and Aalen-Johansen cancer risks by treatment arm."""
    summary_rows: list[dict[str, float]] = []
    curve_rows: list[dict[str, float]] = []
    grid_days = np.arange(0, int(max(horizons_years) * 365.25) + 31, 30)
    for arm, label in ((0, "comparator"), (1, "glp1ra")):
        sub = frame[frame["Treatment"].eq(arm)]
        if sub.empty:
            continue
        time = sub["TimeDays"].to_numpy(float)
        event_type = sub["EventType"].to_numpy(np.uint8)
        weight = sub["Weight"].to_numpy(float)
        order = np.argsort(time, kind="mergesort")
        time, event_type, weight = time[order], event_type[order], weight[order]
        unique_event_times = np.unique(time[event_type > 0])
        at_risk = np.cumsum(weight[::-1])[::-1]
        km_survival = 1.0
        aj_survival = 1.0
        aj_cif = 0.0
        records = [(0.0, 0.0, 0.0)]
        for t in unique_event_times:
            a = np.searchsorted(time, t, side="left")
            b = np.searchsorted(time, t, side="right")
            risk = float(at_risk[a])
            if risk <= 0:
                continue
            d1 = float(weight[a:b][event_type[a:b] == 1].sum())
            d2 = float(weight[a:b][event_type[a:b] == 2].sum())
            km_survival *= max(1.0 - d1 / risk, 0.0)
            aj_cif += aj_survival * d1 / risk
            aj_survival *= max(1.0 - (d1 + d2) / risk, 0.0)
            records.append((float(t), 1.0 - km_survival, aj_cif))
        rec = np.asarray(records, dtype=float)
        for grid in grid_days:
            pos = np.searchsorted(rec[:, 0], grid, side="right") - 1
            curve_rows.append(
                {
                    "Arm": label,
                    "Day": float(grid),
                    "KMCumulativeIncidence": float(rec[pos, 1]),
                    "AalenJohansenCIF": float(rec[pos, 2]),
                }
            )
        for years in horizons_years:
            day = years * 365.25
            pos = np.searchsorted(rec[:, 0], day, side="right") - 1
            summary_rows.append(
                {
                    "Arm": label,
                    "HorizonYears": float(years),
                    "KMCumulativeIncidence": float(rec[pos, 1]),
                    "AalenJohansenCIF": float(rec[pos, 2]),
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(curve_rows)


def effective_sample_size(weight: np.ndarray) -> float:
    w = np.asarray(weight, dtype=float)
    w = w[np.isfinite(w) & (w > 0)]
    return float(w.sum() ** 2 / np.dot(w, w)) if len(w) else 0.0


def analyze_frame(
    frame: pd.DataFrame,
    design: str,
    method: str,
    site: str,
    lag_months: int,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    row: dict[str, object] = {
        "Design": design,
        "Method": method,
        "CancerSite": site,
        "LagMonths": int(lag_months),
        "N": len(frame),
    }
    for arm, label in ((0, "Comparator"), (1, "Glp1ra")):
        sub = frame[frame["Treatment"].eq(arm)]
        events = int(sub["CancerEvent"].sum())
        deaths = int(sub["DeathEvent"].sum())
        py = float(np.sum(sub["Weight"] * sub["TimeDays"]) / 365.25)
        row[f"{label}Patients"] = len(sub)
        row[f"{label}Events"] = events
        row[f"{label}CompetingDeaths"] = deaths
        row[f"{label}PersonYears"] = py
        row[f"{label}IncidenceRatePer1000PY"] = (
            1000.0 * float(np.sum(sub["Weight"] * sub["CancerEvent"])) / py
            if py > 0
            else np.nan
        )
        row[f"{label}ESS"] = effective_sample_size(sub["Weight"].to_numpy())
    cox = weighted_cox_binary(
        frame["TimeDays"].to_numpy(),
        frame["CancerEvent"].to_numpy(),
        frame["Treatment"].to_numpy(),
        frame["Weight"].to_numpy(),
        frame["Cluster"].to_numpy(),
        clusters_are_unique=(method != "matching"),
    )
    for key, value in cox.items():
        row[f"Cox_{key}"] = value
    risk, curve = weighted_cif_at_horizons(frame)
    for years in HORIZONS:
        r0 = risk[(risk["Arm"] == "comparator") & (risk["HorizonYears"] == years)]
        r1 = risk[(risk["Arm"] == "glp1ra") & (risk["HorizonYears"] == years)]
        if not r0.empty and not r1.empty:
            for metric, prefix in (
                ("KMCumulativeIncidence", "KM"),
                ("AalenJohansenCIF", "AJ"),
            ):
                v0, v1 = float(r0.iloc[0][metric]), float(r1.iloc[0][metric])
                row[f"{prefix}RiskComparator{int(years)}Y"] = v0
                row[f"{prefix}RiskGlp1ra{int(years)}Y"] = v1
                row[f"{prefix}RiskDifference{int(years)}Y"] = v1 - v0
    curve["Design"] = design
    curve["Method"] = method
    curve["CancerSite"] = site
    curve["LagMonths"] = lag_months
    return row, risk, curve


def benjamini_hochberg(p_values: pd.Series) -> pd.Series:
    p = pd.to_numeric(p_values, errors="coerce").to_numpy(float)
    out = np.full(len(p), np.nan)
    good = np.isfinite(p)
    if good.any():
        values = p[good]
        order = np.argsort(values)
        ranked = values[order]
        adjusted = np.minimum.accumulate(
            (ranked * len(ranked) / np.arange(1, len(ranked) + 1))[::-1]
        )[::-1]
        temp = np.empty(len(values))
        temp[order] = np.minimum(adjusted, 1.0)
        out[good] = temp
    return pd.Series(out, index=p_values.index)


# %% Covariate-adjusted Cox analysis

COVARIATES = (
    "AgeAtIndex",
    "SexFemale",
    "LogBaselineHospitalAdmissionCount",
    "LogBaselineEncounterCount",
    "BaselineAnticoagulant",
    "BaselineAspirin",
    "BaselineSmoking",
    "BaselineMetformin",
    "BaselineInsulin",
    "BaselinePrediabetes",
    "BaselineCardiovascularDx",
    "BaselineCancerScreening",
)


def fit_breslow_pair_cluster(
    time, cancer_event, X, cluster, variable_names, max_iter=35, tol=1e-8
):
    """Multivariable Cox with Breslow ties and pair-cluster sandwich SE.

    Daily observed times are positive integers after classify_followup. Grouping
    by day makes this O(n*p^2 + t*p^2) per step rather than O(n*#events).
    All covariates are fixed at baseline, with treatment unstandardized.
    """
    T = np.asarray(time, dtype=np.float64)
    e = np.asarray(cancer_event, dtype=np.uint8)
    A = np.asarray(X, dtype=np.float64)
    groups = np.asarray(cluster, dtype=np.int64)
    if A.ndim != 2 or len(T) != A.shape[0] or len(e) != len(T) or len(groups) != len(T):
        raise ValueError("Cox input dimensions do not agree")
    if not (np.isfinite(A).all() and np.isfinite(T).all() and (T > 0).all()):
        raise ValueError("Non-finite covariates or invalid follow-up times")
    if not np.allclose(T, np.rint(T)):
        raise ValueError("TimeDays must be integer days")
    if not set(np.unique(e).tolist()).issubset({0, 1}):
        raise ValueError("Outcome must be binary")
    if (e == 1).sum() < 30:
        raise ValueError("Too few events for this sensitivity analysis")
    if (groups < 0).any():
        raise ValueError("Pair identifiers must be nonnegative")
    d = T.astype(np.int32)
    m = len(d)
    p = A.shape[1]
    if len(variable_names) != p:
        raise ValueError("Variable list does not match the model")
    nday = int(np.max(d)) + 1
    counts = np.bincount(d[e == 1], minlength=nday).astype(np.float64)
    event_days = np.flatnonzero(counts > 0)
    if not len(event_days):
        raise RuntimeError("No observed events")
    event_x = np.zeros((len(event_days), p), dtype=np.float64)
    for j in range(p):
        bx = np.bincount(d[e == 1], weights=A[e == 1, j], minlength=nday)
        event_x[:, j] = bx[event_days]
    sum_event_x = event_x.sum(axis=0)
    total_events = int(np.sum(e))
    dd = counts[event_days]

    # Model likelihood, score, and observed information.
    def components(beta, with_info=True):
        eta = A @ beta
        if np.max(eta) > 40 or np.min(eta) < -40:
            raise ArithmeticError("Extreme fitted linear predictor; unstable adjustment")
        v = np.exp(eta)
        base = np.bincount(d, weights=v, minlength=nday)
        S0 = np.cumsum(base[::-1])[::-1][event_days]
        if np.any(S0 <= 0):
            raise ArithmeticError("Empty Cox risk set")
        S1 = np.zeros((len(event_days), p), dtype=np.float64)
        for j in range(p):
            b = np.bincount(d, weights=v * A[:, j], minlength=nday)
            S1[:, j] = np.cumsum(b[::-1])[::-1][event_days]
        mu = S1 / S0[:, None]
        score = sum_event_x - np.sum(dd[:, None] * mu, axis=0)
        ll = float(np.dot(sum_event_x, beta) - np.dot(dd, np.log(S0)))
        if not with_info:
            return ll, score, None, mu, S0, v
        info = -np.einsum("i,ij,ik->jk", dd, mu, mu)
        for a in range(p):
            for b in range(a, p):
                z = np.bincount(d, weights=v * A[:, a] * A[:, b], minlength=nday)
                s2 = np.cumsum(z[::-1])[::-1][event_days]
                inc = float(np.sum(dd * s2 / S0))
                info[a, b] += inc
                if a != b:
                    info[b, a] += inc
        info = (info + info.T) / 2
        return ll, score, info, mu, S0, v

    beta = np.zeros(p, dtype=np.float64)
    converged = False
    for i in range(max_iter):
        ll, score, info, mu, S0, _ = components(beta)
        eigen = np.linalg.eigvalsh(info)
        if eigen.min() <= 1e-8:
            raise ArithmeticError(
                "Outcome model information matrix singular; drop redundant covariates"
            )
        step = np.linalg.solve(info, score)
        size = float(np.max(np.abs(step)))
        if not np.isfinite(size):
            raise ArithmeticError("Nonfinite Cox Newton step")
        scale = 1.0
        while scale > 1e-5:
            try:
                trial_ll, *_ = components(beta + scale * step, with_info=False)
            except ArithmeticError:
                trial_ll = -np.inf
            if trial_ll >= ll - 1e-7:
                break
            scale /= 2
        if scale <= 1e-5:
            raise ArithmeticError("Cox line search failed to improve likelihood")
        beta += scale * step
        if size * scale < tol:
            converged = True
            break
    if not converged:
        # Near-perfect score zero also indicates valid convergence, even if
        # step tolerance was narrowly missed due to floating rounding.
        _, score, info, _, _, _ = components(beta)
        if np.max(np.abs(score)) < 1e-5:
            converged = True
    if not converged:
        raise ArithmeticError("Cox failed convergence check")
    ll, score, info, mu, S0, v = components(beta)
    invI = np.linalg.inv(info)
    # Lin-Wei pair-clustered score residuals at fitted beta.
    # At each event day j, d_j/S0_j and d_j*mu_j/S0_j. Sum through T_i.
    h0 = np.zeros(nday, dtype=np.float64)
    h0[event_days] = dd / S0
    cum0 = np.cumsum(h0)
    cum1 = np.zeros((nday, p), dtype=np.float64)
    for j in range(p):
        b = np.zeros(nday, dtype=np.float64)
        b[event_days] = dd * mu[:, j] / S0
        cum1[:, j] = np.cumsum(b)
    event_day_pos = np.searchsorted(event_days, d[e == 1])
    mu_fail = mu[event_day_pos]
    # Each pair has 2 rows. Accumulate their influence before covariance.
    group_inv = np.unique(groups, return_inverse=True)[1]
    g = int(group_inv.max()) + 1
    clustered = np.zeros((g, p), dtype=np.float64)
    for j in range(p):
        u = -v * (A[:, j] * cum0[d] - cum1[d, j])
        u[e == 1] += A[e == 1, j] - mu_fail[:, j]
        clustered[:, j] = np.bincount(group_inv, weights=u, minlength=g)
    meat = clustered.T @ clustered
    cov = invI @ meat @ invI
    cov = (cov + cov.T) / 2
    cov *= g / (g - 1)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    if not (np.isfinite(se).all() and (se > 0).all()):
        raise ArithmeticError("Nonpositive robust SE")
    rows = []
    for j, name in enumerate(variable_names):
        z = float(beta[j] / se[j])
        rows.append(
            {
                "Variable": name,
                "LogHR": float(beta[j]),
                "RobustSE": float(se[j]),
                "HR": float(np.exp(beta[j])),
                "CI_lower": float(np.exp(beta[j] - stats.norm.ppf(0.975) * se[j])),
                "CI_upper": float(np.exp(beta[j] + stats.norm.ppf(0.975) * se[j])),
                "P_value": float(2 * stats.norm.sf(abs(z))),
            }
        )
    return {
        "rows": rows,
        "converged": converged,
        "iterations": i + 1,
        "events": total_events,
        "n": m,
        "pairs": g,
        "score_max_abs": float(np.max(np.abs(score))),
        "partial_log_likelihood": ll,
    }


# %% Bootstrap confidence intervals with matched-pair resampling


BOOTSTRAP_HORIZONS = (3, 5)


def prepare_bootstrap(frame):
    """Prepare precomputed time/index masks and dense, consecutive pair IDs."""
    pair, dense = np.unique(frame["Cluster"].to_numpy(np.int64), return_inverse=True)
    n_pairs = len(pair)
    if n_pairs * 2 != len(frame):
        raise RuntimeError("Frame is not complete 1:1 pairs")
    arm = frame["Treatment"].to_numpy(np.uint8)
    time = np.asarray(np.rint(frame["TimeDays"].to_numpy(np.float64)), dtype=np.int32)
    if np.any(time < 1):
        raise RuntimeError("Invalid nonpositive time")
    ev = frame["EventType"].to_numpy(np.uint8)
    # Cross check one of each arm in every pair.
    if np.any(np.bincount(dense[arm == 1], minlength=n_pairs) != 1) or np.any(
        np.bincount(dense[arm == 0], minlength=n_pairs) != 1
    ):
        raise RuntimeError("Pair arm consistency failed")
    byarm = []
    for treatment in (1, 0):
        take = arm == treatment
        t = time[take]
        e = ev[take]
        k = dense[take].astype(np.int32)
        byarm.append((t, e, k))
    return n_pairs, byarm


def risk_at_horizons(t, e, k, pair_weight, horizons=BOOTSTRAP_HORIZONS):
    """AJ cumulative incidence at fixed horizons via exact daily event sums.

    Follow-up is recorded in whole days. At each exact event day,
    at-risk patients include events and censors at the same time.
    """
    w = pair_weight[k]
    mx = max(int(t.max()), int(max(horizons) * 365.25) + 1)
    total = np.bincount(t, weights=w, minlength=mx + 1)
    c = np.bincount(t[e == 1], weights=w[e == 1], minlength=mx + 1)
    d = np.bincount(t[e == 2], weights=w[e == 2], minlength=mx + 1)
    at_risk = np.cumsum(total[::-1], dtype=float)[::-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        hazard_all = np.divide(c + d, at_risk, out=np.zeros_like(c), where=at_risk > 0)
        cancer_h = np.divide(c, at_risk, out=np.zeros_like(c), where=at_risk > 0)
    if np.any(hazard_all > 1 + 1e-8):
        raise RuntimeError("Invalid AJ hazard > 1")
    remaining = 1 - np.clip(hazard_all, 0, 1)
    survival_after = np.cumprod(remaining)
    survival_before = np.empty_like(survival_after)
    survival_before[0] = 1.0
    survival_before[1:] = survival_after[:-1]
    cumulative = np.cumsum(survival_before * cancer_h)
    return np.array(
        [
            cumulative[min(int(np.floor(years * 365.25)), len(cumulative) - 1)]
            for years in horizons
        ],
        dtype=float,
    )


def bootstrap_pairs(frame, design, date_scenario, reps, seed, log_every):
    npairs, byarm = prepare_bootstrap(frame)
    g_n = int(frame.loc[frame.Treatment.eq(1), "CancerEvent"].sum())
    c_n = int(frame.loc[frame.Treatment.eq(0), "CancerEvent"].sum())
    ones = np.ones(npairs, dtype=np.float64)
    point = np.vstack([risk_at_horizons(*x, ones) for x in byarm])
    # Verify daily sums against the event-time estimator.
    actual, _ = weighted_cif_at_horizons(frame, tuple(float(x) for x in BOOTSTRAP_HORIZONS))
    for a, label in ((0, "glp1ra"), (1, "comparator")):
        for j, year in enumerate(BOOTSTRAP_HORIZONS):
            expected = float(
                actual.loc[
                    (actual.Arm == label) & (actual.HorizonYears == float(year)),
                    "AalenJohansenCIF",
                ].iloc[0]
            )
            if abs(point[a, j] - expected) > 1e-10:
                raise RuntimeError(
                    f"Daily and event-time estimates disagree for {label}/{year}y: "
                    f"{point[a, j]:.12f} vs {expected:.12f}"
                )
    log("Daily AJ agrees with the original estimator")
    log(
        f"{design} [{date_scenario}]: fixed matched pairs {npairs:,}, cancer events G/C {g_n:,}/{c_n:,}"
    )
    for j, y in enumerate(BOOTSTRAP_HORIZONS):
        log(
            f"  {y}y: AJ risks G/C {point[0, j] * 100:.6f}% / {point[1, j] * 100:.6f}%, "
            f"RD {(point[0, j] - point[1, j]) * 1000:+.6f} per 1000"
        )
    if reps < 100:
        raise ValueError("At least 100 bootstrap resamples required")
    samples = np.empty((reps, 2, 2), dtype=np.float64)
    rng = np.random.default_rng(seed)
    for r in range(reps):
        # Independently resample complete PAIRS, both patients get same count.
        counts = np.bincount(
            rng.integers(0, npairs, size=npairs, dtype=np.int32), minlength=npairs
        ).astype(np.float64)
        samples[r] = np.vstack([risk_at_horizons(*x, counts) for x in byarm])
        if (r + 1) % log_every == 0 or (r + 1) == reps:
            log(f"  bootstrap {r + 1}/{reps}")
    output = []
    for j, year in enumerate(BOOTSTRAP_HORIZONS):
        g = point[0, j]
        c = point[1, j]
        bg = samples[:, 0, j]
        bc = samples[:, 1, j]
        brd = bg - bc
        gl, gu = np.quantile(bg, [0.025, 0.975])
        cl, cu = np.quantile(bc, [0.025, 0.975])
        dl, du = np.quantile(brd, [0.025, 0.975])
        item = {
            "Design": design,
            "EventDateVersion": date_scenario,
            "LagMonths": 12,
            "HorizonYears": year,
            "MatchedPairs": npairs,
            "GLP1Events": g_n,
            "ComparatorEvents": c_n,
            "BootstrapPairs": npairs,
            "BootstrapReplications": reps,
            "BootstrapSeed": seed,
            "GLP1_CIF_percent": 100 * g,
            "GLP1_CIF_95CI_lower_percent": 100 * gl,
            "GLP1_CIF_95CI_upper_percent": 100 * gu,
            "Comparator_CIF_percent": 100 * c,
            "Comparator_CIF_95CI_lower_percent": 100 * cl,
            "Comparator_CIF_95CI_upper_percent": 100 * cu,
            "RD_per1000": 1000 * (g - c),
            "RD_95CI_lower_per1000": 1000 * dl,
            "RD_95CI_upper_per1000": 1000 * du,
            "Method": "Fixed-pair nonparametric bootstrap; Aalen-Johansen; death competing",
            "CI_condition": "Conditional on observed matched pairs; no rematching or PS refitting",
        }
        output.append(item)
        log(
            f"{year}y CIF GLP1 {100 * g:.5f}% [{100 * gl:.5f}, {100 * gu:.5f}]; "
            f"Comparator {100 * c:.5f}% [{100 * cl:.5f}, {100 * cu:.5f}]; "
            f"RD/1000 {1000 * (g - c):+.5f} [{1000 * dl:+.5f}, {1000 * du:+.5f}]"
        )
    return output


# %% Medication follow-up and measured BMI


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def aj(label, origin, obs, death, event):
    origin, obs, death, event = [
        np.asarray(x, dtype=np.int64) for x in (origin, obs, death, event)
    ]
    if not len(origin):
        return [dict(Analysis=label, N=0, Status="empty risk set")]
    require(
        (obs >= origin).all() and ((event == NULL_DAY) | (event >= origin)).all(),
        "Observation or event precedes the analysis origin.",
    )
    hit = (event != NULL_DAY) & (event <= obs) & (event <= death)
    died = ~hit & (death != NULL_DAY) & (death <= obs)
    time = np.where(hit, event, np.where(died, death, obs)) - origin
    require((time >= 0).all(), "Negative follow-up.")
    frame = pd.DataFrame(
        dict(
            Treatment=1,
            TimeDays=time,
            Weight=1.0,
            EventType=np.select([hit, died], [1, 2], default=0),
        )
    )
    estimates, _ = weighted_cif_at_horizons(frame, (1, 3, 5))
    rows = []
    for x in estimates.itertuples():
        day = x.HorizonYears * 365.25
        at, ne = int((time >= day).sum()), int((hit & (time <= day)).sum())
        supported = at >= 11 and ne >= 11
        rows.append(
            dict(
                Analysis=label,
                N=len(time),
                Years=x.HorizonYears,
                AtRisk=at,
                EventsByHorizon=ne,
                CIF_pct=100 * x.AalenJohansenCIF if supported else None,
                Status="estimated" if supported else "limited support",
            )
        )
    return rows


def measured(x):
    x = pd.to_numeric(x, errors="raise")
    values = x.dropna()
    q = values.quantile([0.25, 0.5, 0.75]).tolist() if len(values) >= 11 else [None] * 3
    return dict(
        N=len(x),
        Measured=len(values),
        Measured_pct=100 * len(values) / len(x) if len(x) else None,
        Q1=q[0],
        Median=q[1],
        Q3=q[2],
    )


# %% Baseline pairs, clinical outcomes and sensitivity analyses


def validate_pairs(pairs, d):
    t, c = (pairs[k].to_numpy() for k in ("TreatedSourceRow", "ComparatorSourceRow"))
    check(pairs.PairId.is_unique and len(t) > 0, "Missing or duplicate pair")
    check(np.all((t >= 0) & (c >= 0) & (t < len(d)) & (c < len(d))), "Unlinked pair")
    check(np.unique(np.r_[t, c]).size == 2 * len(t), "Reuse in baseline matching")
    arm = d.Treatment.to_numpy()
    check(np.all((arm[t] == 1) & (arm[c] == 0)), "Pair arm mismatch")
    st = d.Stratum.to_numpy()
    check(np.all(st[t] == st[c]), "Pair crosses calendar strata")


def baseline(d, sex, design, variant, cfg, work, frozen):
    names = analysis_features(sex)
    data = allocate_design(work, len(d), names)
    data.cohort_row_id[:] = d.Row
    data.fold_key[:] = d.FoldKey
    data.treatment[:] = d.Treatment
    data.stratum[:] = d.Stratum
    for sl in slices(len(d), cfg.chunk_size):
        data.x[sl] = d.iloc[sl][list(names)].to_numpy(np.float32)
    if frozen:
        # Scores are required for before/after diagnostics. Pair order defines bootstrap order.
        a = pd.read_csv(frozen / f"scores_{sex}.csv", usecols=["Row", "PS"])
        check(a.Row.is_unique and len(a) == len(d), "Invalid score roster")
        score = a.set_index("Row").PS.reindex(d.Row).to_numpy(float)
        check(np.all((score > 0) & (score < 1)), "Invalid supplied scores")
        p = pd.read_csv(frozen / f"pairs_{sex}.csv", usecols=["Treated", "Comparator"])
        ix = pd.Index(d.Row)
        pairs = pd.DataFrame(
            dict(
                PairId=np.arange(len(p)) + 1,
                TreatedSourceRow=ix.get_indexer(p.Treated),
                ComparatorSourceRow=ix.get_indexer(p.Comparator),
            )
        )
        qc = pd.DataFrame([{"Mode": "supplied"}])
    else:
        calibrate = variant == "products" and design == DESIGNS[0]
        score, model, qc = fit_propensity(
            data,
            work,
            cfg.chunk_size,
            cfg.epochs,
            cfg.seed,
            cfg.alphas,
            cfg.validation_modulus,
            calibrate,
        )
        qc = qc.assign(
            Mode="refit", Calibrated=calibrate, Selected=qc.alpha.eq(model["selected_alpha"])
        )
    overlap, meta = overlap_region(score, data.treatment, cfg.trim_quantile)
    if not frozen:
        pairs, match = perform_matching(data, score, overlap, cfg.caliper_multiplier, cfg.seed)
        caliper = match["caliper_logit_ps"]
    else:
        logit = np.log(score / (1 - score))
        caliper = cfg.caliper_multiplier * np.sqrt(
            np.mean([np.var(logit[overlap & (data.treatment == a)], ddof=1) for a in [0, 1]])
        )
    validate_pairs(pairs, d)
    check(len(pairs) >= cfg.minimum_pairs, "Too few baseline matches")
    used = matching_weights(data, pairs).astype(bool)
    check(overlap[used].all(), "Matched row outside empirical overlap")
    if frozen:
        dist = np.abs(logit[pairs.TreatedSourceRow] - logit[pairs.ComparatorSourceRow])
        check(np.all(dist <= caliper), "Supplied scores and roster disagree on caliper")
    flow = []
    for arm in (1, 0):
        x = data.treatment == arm
        flow.append(
            dict(
                Arm=arm,
                Baseline=x.sum(),
                Outside=(~overlap & x).sum(),
                Unmatched=(x & overlap & ~used).sum(),
                Matched=len(pairs),
                Caliper=caliper,
                Lower=meta["overlap_lower"],
                Upper=meta["overlap_upper"],
            )
        )
    return data, score, pairs, used, qc, flow


def eligibility(d, lag, field="Primary"):
    start = add_months_to_days(d.Index.to_numpy(), lag)
    return np.select(
        [d.Stop <= start, (d[field] <= start) & (d[field] <= d.Death), d.Death <= start],
        [1, 2, 3],
        default=0,
    )


def effect(f, design, site, lag=12):
    check(len(f) > 0, "Empty risk set")
    result, _, curve = analyze_frame(f, design, "matching", site, lag)
    check((f.Weight == 1).all(), "Unexpected weight")
    return result, curve


def adjusted(d, f):
    x = d.loc[f.SourceRow, list(COVARIATES)].to_numpy(np.float64)
    sd = x.std(axis=0)
    use = np.isfinite(sd) & (sd > 1e-8)
    z = (x[:, use] - x[:, use].mean(axis=0)) / sd[use]
    names = ["Treatment", *np.array(COVARIATES)[use]]
    fit = fit_breslow_pair_cluster(
        f.TimeDays, f.CancerEvent, np.column_stack([f.Treatment, z]), f.Cluster, names
    )
    check(fit["converged"], "Adjusted model failed")
    return fit["rows"]


def controls(d, primary, design, add):
    """Recreate analysis 18 with each pair removed if either participant is ineligible."""
    rows = primary.SourceRow.to_numpy()
    start = add_months_to_days(d.Index.to_numpy()[rows], 12)
    x = d.loc[
        rows, ["Index", "Treatment", "Skin", "Gallstones", "SkinHistory", "Cholecystectomy"]
    ].reset_index(drop=True)
    for outcome, extra in [("Skin", "SkinHistory"), ("Gallstones", "Cholecystectomy")]:
        first = x[outcome].to_numpy()
        prior = first <= start
        for definition in ["diagnosis", "expanded"]:
            own = prior | ((x[extra].to_numpy() <= start) & (definition == "expanded"))
            keep = ~primary.Cluster.isin(primary.Cluster[own]).to_numpy()
            for a in (1, 0):
                s = x.Treatment.to_numpy() == a
                add(
                    "S07B",
                    [
                        dict(
                            Outcome=outcome,
                            Definition=definition,
                            Arm=a,
                            Starting=s.sum(),
                            ThroughIndex=(s & (first <= x.Index)).sum(),
                            ThroughLandmark=(s & prior & (first > x.Index)).sum(),
                            Additional=(s & own & ~prior).sum(),
                            PartnerOnly=(s & ~own & ~keep).sum(),
                            Retained=(s & keep).sum(),
                        )
                    ],
                )
            fr = classify_followup(
                rows[keep],
                d.Treatment.to_numpy(),
                np.ones(len(d)),
                primary.Cluster.to_numpy()[keep],
                followup(d, pd.DataFrame(columns=["site"])),
                d[outcome].to_numpy(),
                12,
            )
            check(len(fr) == keep.sum(), "Incomplete control pairs")
            r, _ = effect(fr, design, outcome)
            add("S07A", [{**r, "Definition": definition}])


def table13(d, sites, f, add):
    rows = f.SourceRow.to_numpy()
    x = d.loc[rows, ["Index", "End", "Primary", "Confirmed"]]
    ix = np.full(len(d), -1, dtype=np.int64)
    ix[rows] = np.arange(len(rows))
    mapped = sites.assign(pos=ix[sites.pos])
    z = count_sites(
        mapped[mapped.pos >= 0],
        f.Treatment.to_numpy(),
        add_months_to_days(x.Index, 12),
        x.End.to_numpy(),
        x.Primary.to_numpy(),
        x.Confirmed.to_numpy(),
        f.CancerEvent.to_numpy(bool),
        NULL_DAY,
    )
    add(
        "S13",
        [
            dict(Arm=a, Component=k, AnySite=n, AssignedDate=m)
            for a, items in z.items()
            for k, (n, m) in items.items()
        ],
    )


def followup_summary(d, f, design, pairs, add):
    rows = f.SourceRow.to_numpy()
    x = d.loc[
        rows,
        [
            "Index",
            "Treatment",
            "Year",
            "Agent",
            "FirstUse",
            "Stop",
            "End",
            "Death",
            *[f"BMI{m}" for m in WINDOWS],
        ],
    ].reset_index(drop=True)
    x["Pair"] = f.Cluster.to_numpy()
    t = x.Treatment.eq(1)
    for a in [1, 0]:
        z = f[f.Treatment == a]
        q = np.quantile(z.TimeDays / 30.4375, [0.25, 0.5, 0.75])
        add(
            "followup",
            [
                dict(
                    Arm=a,
                    Q1=q[0],
                    Median=q[1],
                    Q3=q[2],
                    AtRisk3=(z.TimeDays >= 3 * 365.25).sum(),
                    AtRisk5=(z.TimeDays >= 5 * 365.25).sum(),
                    N=len(z),
                    Events=z.CancerEvent.sum(),
                    Deaths=z.DeathEvent.sum(),
                )
            ],
        )
    for field in ["Agent", "Year"]:
        for label, g in x[t].groupby(field, observed=True):
            y = f[f.Cluster.isin(g.Pair)]
            inf = dict(By=field, Level=str(label), Pairs=len(g))
            for year in (3, 5):
                for a in [1, 0]:
                    add(
                        "S08B",
                        [
                            {
                                **inf,
                                "Years": year,
                                "Arm": a,
                                "AtRisk": (
                                    (y.Treatment == a) & (y.TimeDays >= 365.25 * year)
                                ).sum(),
                            }
                        ],
                    )
            if y.groupby("Treatment").CancerEvent.sum().min() < 11:
                add("S08A", [{**inf, "Cox_status": "sparse"}])
            else:
                model = weighted_cox_binary(
                    y.TimeDays, y.CancerEvent, y.Treatment, y.Weight, y.Cluster
                )
                add("S08A", [{**inf, **{"Cox_" + k: v for k, v in model.items()}}])
    b = x[~t]
    lm = add_months_to_days(b.Index, 12)
    naive = b.FirstUse.to_numpy() > lm
    add("S08C_support", [dict(Measure="No use through landmark", N=len(b), Count=naive.sum())])
    add(
        "S08C",
        aj(
            "Subsequent use from landmark",
            lm[naive],
            b.Stop[naive],
            b.Death[naive],
            b.FirstUse[naive],
        ),
    )
    b = d.loc[
        pairs.TreatedSourceRow,
        ["Index", "FirstFill", "IndexSupply", "Gap60", "Stop", "UnknownSupply", "Death"],
    ]
    valid = (b.FirstFill == b.Index) & b.IndexSupply.notna()
    add("S08C_support", [dict(Measure="Usable index dispensing", N=len(b), Count=valid.sum())])
    b = b[valid]
    add(
        "S08C",
        aj(
            "Recorded refill gap from index",
            b.Index,
            np.minimum(b.Stop, b.UnknownSupply),
            b.Death,
            b.Gap60,
        ),
    )
    for m in WINDOWS:
        for a in (1, 0):
            selected = (x.Treatment == a) & (x.End >= add_months_to_days(x.Index, m))
            y = x.loc[selected, f"BMI{m}"]
            diff = measured(y - x.loc[selected, "BMI0"])
            add(
                "S08D",
                [
                    dict(
                        Month=m,
                        Arm=a,
                        **measured(y),
                        Both=diff["Measured"],
                        Change=diff["Median"],
                        ChangeQ1=diff["Q1"],
                        ChangeQ3=diff["Q3"],
                    )
                ],
            )


def describe(d, used, f, add):
    retained = np.zeros(len(d), bool)
    retained[f.SourceRow] = True
    for a in [1, 0]:
        x = d.loc[d.Treatment == a, ["HbA1cMax", *DIABETES_FIELDS, "BaselineMetformin"]]
        y = x.HbA1cMax
        add(
            "S05A",
            [
                dict(
                    Arm=a,
                    **measured(y),
                    High=(y >= 6.5).sum(),
                    **{k: x[k].sum() for k in (*DIABETES_FIELDS, "BaselineMetformin")},
                )
            ],
        )
        x = d.loc[retained & (d.Treatment == a), ["Product", "Agent"]]
        if not x.Agent.eq("nonuse").all():
            products = (
                x.groupby(["Agent", "Product"], observed=True).size().reset_index(name="N")
            )
            products["Label"] = [
                product(k, v) for k, v in zip(products.Agent, products.Product)
            ]
            counts = products.groupby(["Agent", "Label"], observed=True).N.sum().reset_index()
            add("S02A" if a else "S02B", counts)
    for group, keep in [
        ("retained", retained),
        ("never_matched", ~used & (eligibility(d, 12) == 0)),
    ]:
        x = d.loc[
            keep & d.Treatment.eq(1),
            [
                "AgeAtIndex",
                "BMI0",
                "HbA1cMax",
                "Encounters",
                "Admissions",
                "BaselineCancerScreening",
                "SexFemale",
                "Agent",
                "Year",
            ],
        ]
        for k in [
            "AgeAtIndex",
            "BMI0",
            "HbA1cMax",
            "Encounters",
            "Admissions",
            "BaselineCancerScreening",
            "SexFemale",
        ]:
            y = x[k]
            add(
                "S09B_S11",
                [
                    dict(
                        Group=group,
                        Variable=k,
                        **measured(y),
                        Mean=y.mean(),
                        Sum=y.sum(),
                    )
                ],
            )
        era = pd.cut(
            x.Year, [2014, 2019, 2022, 2025], labels=["2015-2019", "2020-2022", "2023-2025"]
        )
        for k in [x.Agent, era]:
            for v, n in k.value_counts().items():
                if n:
                    add(
                        "S09B_S11",
                        [
                            dict(
                                Group=group,
                                Variable=str(v),
                                N=len(x),
                                Count=n,
                                Percent=100 * n / len(x),
                            )
                        ],
                    )


def restrict(d, variant, design):
    if variant == "diabetes":
        return ~((d[list(DIABETES_FIELDS)] == 1).any(axis=1) | d.HbA1cMax.ge(6.5))
    name = d.Product.str.upper()

    def named(mapping):
        return np.logical_or.reduce(
            [
                (name.str.contains(k, regex=False) & d.Agent.eq(v)).to_numpy()
                for k, v in mapping.items()
            ]
        )

    alternative = named(COMBOS) if design == DESIGNS[0] else d.RegistrySample.eq(1)
    return (d.Treatment.eq(1) & named(STRICT_BRANDS)) | (d.Treatment.eq(0) & alternative)


# %% Analysis by sex, comparator and sensitivity cohort


def run_group(d, sites, sex, design, variant, work, cfg, output, frozen=None):
    def add(table, value):
        data = pd.DataFrame(value)
        if not data.empty:
            output.setdefault(table, []).append(
                data.assign(Design=design, Population=sex, Variant=variant)
            )

    data, score, pairs, used, qc, flow = baseline(d, sex, design, variant, cfg, work, frozen)
    add("validation", qc)
    fu = followup(d, sites)

    def frame(day, lag=12):
        return matched_followup(pairs, data, fu, day, lag)

    main = frame(d.Primary.to_numpy() if variant == "base" else d.Confirmed.to_numpy())
    check(len(main) // 2 >= cfg.minimum_pairs, "Insufficient eligible pairs")
    for row in flow:
        row["Retained"] = len(main) // 2
    add("S09A", flow)
    matched = np.zeros(len(d), bool)
    matched[main.SourceRow] = True
    for phase, mask in [
        ("Baseline", np.ones(len(d), bool)),
        ("Matched", used),
        ("Landmark", matched),
    ]:
        smd, *_ = arm_balance(data, mask, cfg.chunk_size)
        add("S04", pd.DataFrame(dict(Variable=data.feature_names, Phase=phase, SMD=smd)))
        if sex == "all" and variant == "base" and phase != "Landmark":
            logits = np.log(score[mask] / (1 - score[mask]))
            hist_edges = np.linspace(logits.min(), logits.max(), 61)
            for a in [1, 0]:
                hist, edges = np.histogram(
                    logits[data.treatment[mask] == a], bins=hist_edges, density=True
                )
                add(
                    "ps_histogram",
                    pd.DataFrame(
                        dict(Phase=phase, Arm=a, Left=edges[:-1], Right=edges[1:], Density=hist)
                    ),
                )
    if variant != "base":
        r, _ = effect(main, design, "confirmed_site")
        add("S05B" if variant == "diabetes" else "products_sensitivity", [r])
        return
    for lag in LAGS:
        y = main if lag == 12 else frame(d.Primary.to_numpy(), lag)
        r, curve = effect(y, design, "composite", lag)
        check(r["Cox_status"] == "ok", "Composite Cox model failed")
        add("effects", [r])
        if lag == 12:
            add("cif", curve[curve.Day <= 5 * 365.25 + 30])
        reason = eligibility(d, lag)
        for a in (1, 0):
            mask = d.Treatment.to_numpy() == a
            local = reason[used & mask]
            add(
                "S10",
                [
                    dict(
                        Arm=a,
                        Months=lag,
                        Baseline=mask.sum(),
                        IndividuallyEligible=((reason == 0) & mask).sum(),
                        BaselineMatched=len(local),
                        Observation=(local == 1).sum(),
                        Cancer=(local == 2).sum(),
                        Death=(local == 3).sum(),
                        PartnerOnly=(local == 0).sum() - len(y) // 2,
                        Retained=len(y) // 2,
                        Events=int(y.loc[y.Treatment == a, "CancerEvent"].sum()),
                    )
                ],
            )
    site_rows = []
    family = [s for s in SITES if sex != "male" or s not in FEMALE_SITES]
    for site in family:
        dates = dense_event_days(fu, site, len(d))
        r, _ = effect(frame(dates), design, site)
        if r["Cox_status"] == "ok":
            delta = norm.ppf(1 - 0.025 / len(family)) * r["Cox_robust_se"]
            r.update(
                BonferroniLow=np.exp(r["Cox_log_hr"] - delta),
                BonferroniHigh=np.exp(r["Cox_log_hr"] + delta),
            )
        site_rows.append(r)
    by_site = pd.DataFrame(site_rows)
    if "Cox_p_value" in by_site:
        by_site["BH_q"] = benjamini_hochberg(by_site.Cox_p_value)
    add("effects", by_site)
    controls(d, main, design, add)
    if sex != "all":
        return
    primary, _ = effect(main, design, "composite")
    alt, _ = effect(frame(d.Confirmed.to_numpy()), design, "confirmed_site")
    add("S12", [primary, alt])
    days = np.full(len(d), NULL_DAY, np.int32)
    part = sites[sites.site.isin(NINE_SITES)]
    np.minimum.at(days, part.pos.to_numpy(np.int64), part.day.to_numpy(np.int32))
    restricted = classify_followup(
        main.SourceRow, data.treatment, np.ones(len(d)), main.Cluster, fu, days, 12
    )
    check(np.array_equal(main.SourceRow, restricted.SourceRow), "Nine-site roster changed")
    check(
        np.all(restricted.CancerEvent.to_numpy() <= main.CancerEvent.to_numpy()),
        "Non-nested event",
    )
    nine, _ = effect(restricted, design, "nine_sites")
    add("S06", [primary, nine])
    add("S09C", adjusted(d, main))
    table13(d, sites, main, add)
    describe(d, used, main, add)
    followup_summary(d, main, design, pairs, add)
    ci = bootstrap_pairs(main, design, "primary", cfg.bootstrap_reps, cfg.bootstrap_seed, 100)
    for row in ci:
        for a, k in [(1, "GLP1"), (0, "Comparator")]:
            row[k + "_at_risk"] = int(
                ((main.Treatment == a) & (main.TimeDays >= 365.25 * row["HorizonYears"])).sum()
            )
    add("Table_2", ci)


# %% Write design-specific summary tables


def run_design(design, cfg, out, folder=None, frozen=False, restrict_models=True):
    """Analyze one comparator design and export summary tables."""
    out.mkdir(parents=True, exist_ok=False)
    output = {}
    raw = load_folder(folder) if folder else simulate(design, cfg)
    d, sites = prepare(*raw, design, cfg)
    del raw
    for sex in SEXES:
        if sex == "all":
            x, s = d, sites
        else:
            mask = (
                d.SexFemale.eq(1)
                if sex == "female"
                else (d.SexFemale.eq(0) & d.SexOtherUnknown.eq(0))
            )
            x, s = subset(d, sites, mask)
        with tempfile.TemporaryDirectory(dir=out) as work:
            run_group(
                x, s, sex, design, "base", Path(work), cfg, output, folder if frozen else None
            )
        del x, s
    if restrict_models:
        for variant in ["products", "diabetes"]:
            x, s = subset(d, sites, restrict(d, variant, design))
            with tempfile.TemporaryDirectory(dir=out) as work:
                run_group(x, s, "all", design, variant, Path(work), cfg, output)
            del x, s
    for key, batches in output.items():
        table = pd.concat(batches, ignore_index=True)
        table.to_csv(out / (key + ".csv"), index=False)
        if key == "effects":
            rd = table[table.LagMonths == 12][
                [
                    "Population",
                    "CancerSite",
                    "Design",
                    "AJRiskDifference3Y",
                    "AJRiskDifference5Y",
                ]
            ].copy()
            for y in (3, 5):
                rd[f"RD_{y}y_percentage_points"] = rd.pop(f"AJRiskDifference{y}Y") * 100
            rd.to_csv(out / "Table_1.csv", index=False)


# %% Optional example inputs for the same analysis


def simulate(design, cfg):
    """Create independent synthetic cohorts with competing endpoints and matched-set exclusions."""
    rng = np.random.default_rng(cfg.simulation_seed + DESIGNS.index(design))
    n = cfg.simulation_n

    def draw(p):
        return (rng.random(n) < p).astype(np.uint8)

    start, stop, cut = to_day([cfg.study_start, cfg.index_end, cfg.cutoff])
    index = rng.integers(start, stop + 1, n)

    def dates(x, keep=True):
        return (
            pd.to_datetime(np.where(keep, x, np.nan), unit="D").strftime("%Y-%m-%d").to_numpy()
        )

    f = {k: draw(0.11) for k in FLAGS}
    year = pd.to_datetime(index, unit="D").year.to_numpy()
    q = pd.to_datetime(index, unit="D").quarter.to_numpy()
    sex = draw(0.55)
    age = rng.integers(24, 81, n)
    bmi = np.round(rng.uniform(30, 48, n), 1)
    missing = draw(0.15)
    measured = np.where(missing, np.nan, bmi)
    b = np.nan_to_num(measured, nan=35)
    visits = rng.poisson(9, n)
    hosp = rng.poisson(0.4, n)
    f.update(
        AgeAtIndex=age,
        AgeAtIndexSquared=age**2,
        BaselineBmiImputed=b,
        BaselineBmiSquared=b**2,
        BaselineBmiMissing=missing,
        LogDaysFromObesityDiagnosis=np.log1p(rng.integers(1, 500, n)),
        IndexYearCentered=year - 2020,
        IndexYearCenteredSquared=(year - 2020) ** 2,
        SexFemale=sex,
        SexOtherUnknown=np.zeros(n),
        LogBaselineEncounterCount=np.log1p(visits),
        LogBaselineEncounterDays=np.log1p(np.minimum(visits, rng.integers(1, 15, n))),
        LogBaselineEncounterMonths=np.log1p(np.minimum(visits, 6)),
        LogBaselineHospitalAdmissionCount=np.log1p(hosp),
        LogBaselineHospitalAdmissionDays=np.log1p(hosp * 3),
    )
    for i in (2, 3, 4):
        f[f"IndexQ{i}"] = (q == i).astype(int)
    for c in [
        "BaselineType1Diabetes",
        "BaselineDPP4Inhibitor",
        "BaselineSGLT2Inhibitor",
        "BaselineSulfonylurea",
        "BaselineInsulin",
    ]:
        f[c] = draw(0.025)
    tr = draw(
        expit(
            0.044 * (age - 51)
            + 0.14 * (year - 2020)
            + 0.07 * (b - 39)
            + 0.6 * (sex.astype(float) - 0.5)
        )
    )
    a = rng.choice(GLP, n, p=[0.31, 0.19, 0.23, 0.10, 0.07, 0.06, 0.04])
    comp = rng.choice(AOM, n, p=[0.2, 0.31, 0.31, 0.18]) if design == DESIGNS[0] else "nonuse"
    agent = np.where(tr, a, comp)
    name = np.array([BRANDS[k][0] if k in BRANDS else "" for k in agent], object)
    raw = draw(0.1).astype(bool)
    name[raw] = agent[raw]
    end = index + rng.integers(135, 4100, n)
    fill = tr.astype(bool) & (draw(0.6) == 1)
    f.update(
        Row=np.arange(n) + 1,
        FoldKey=rng.permutation(np.arange(n) + 100),
        Treatment=tr,
        Agent=agent,
        Product=name,
        HbA1cMax=np.where(draw(0.4), np.round(rng.uniform(4.5, 7, n), 1), np.nan),
        Encounters=visits,
        Admissions=hosp,
        RegistrySample=(tr == 0).astype(int) if design == DESIGNS[1] else np.zeros(n),
        Index=dates(index),
        RegistryEnd=dates(end),
        Death=dates(index + rng.integers(20, 2800, n), draw(0.17)),
        Skin=dates(index + rng.integers(-300, 2200, n), draw(0.27)),
        Gallstones=dates(index + rng.integers(-300, 2200, n), draw(0.3)),
        SkinHistory=dates(index - 60, draw(0.07)),
        Cholecystectomy=dates(index + 10, draw(0.07)),
        FirstUse=dates(index + rng.integers(1, 3500, n), (tr == 0) & (draw(0.7) == 1)),
        FirstFill=dates(index, fill),
        IndexSupply=np.where(fill, 30, np.nan),
        UnknownSupply=dates(index + 65, fill & (draw(0.1) == 1)),
        Gap60=dates(index + rng.integers(89, 2000, n), fill),
        BMI0=measured,
    )
    for m in WINDOWS[1:]:
        f[f"BMI{m}"] = np.where(
            (add_months_to_days(index, m) <= np.minimum(end, cut)) & draw(0.75).astype(bool),
            np.round(bmi + rng.normal(0, 2, n) - tr * np.log1p(m) / 3, 2),
            np.nan,
        )
    d = pd.DataFrame(f)
    events = []
    for site in SITES:
        use = draw(0.057) == 1
        if site in FEMALE_SITES:
            use &= sex == 1
        if site.startswith("postmenopausal"):
            use &= age >= 50
        r = np.flatnonzero(use)
        when = index[r] + rng.integers(5, 2600, len(r))
        for gap in (0, rng.choice([29, 30, 44, 100], len(r))):
            events.append(pd.DataFrame(dict(Row=r + 1, Site=site, Date=dates(when + gap))))
    return d, pd.concat(events, ignore_index=True)


if __name__ == "__main__":
    main()
