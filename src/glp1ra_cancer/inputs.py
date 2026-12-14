"""Validate an exported analytic cohort. All record linkage stays local."""

from pathlib import Path

import numpy as np
import pandas as pd

from .components import BREAST, SITES, check
from .matching import FEATURES
from .products import AOM, GLP
from .survival import NULL_DAY, FollowupData, to_day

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
