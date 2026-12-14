"""Program-generated software fixtures. No fitted patient distributions or study estimates."""

import numpy as np
import pandas as pd
from scipy.special import expit

from .inputs import DESIGNS, FEMALE_SITES, FLAGS, SITES, WINDOWS
from .products import AOM, BRANDS, GLP
from .survival import add_months_to_days, to_day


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
