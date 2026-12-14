"""Study workflow. Each comparison has a distinct risk set and propensity model."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import bootstrap, medications
from . import matching as ps
from . import survival as sv
from .components import NINE_SITES, SITES, check, count_sites
from .inputs import (
    DESIGNS,
    FEMALE_SITES,
    SEXES,
    WINDOWS,
    followup,
    load_folder,
    prepare,
    subset,
)
from .products import COMBOS, DIABETES_FIELDS, STRICT_BRANDS, product
from .synthetic import simulate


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
    names = ps.analysis_features(sex)
    data = ps.allocate_design(work, len(d), names)
    data.cohort_row_id[:] = d.Row
    data.fold_key[:] = d.FoldKey
    data.treatment[:] = d.Treatment
    data.stratum[:] = d.Stratum
    for sl in ps.slices(len(d), cfg.chunk_size):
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
        score, model, qc = ps.fit_propensity(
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
    overlap, meta = ps.overlap_region(score, data.treatment, cfg.trim_quantile)
    if not frozen:
        pairs, match = ps.perform_matching(
            data, score, overlap, cfg.caliper_multiplier, cfg.seed
        )
        caliper = match["caliper_logit_ps"]
    else:
        logit = np.log(score / (1 - score))
        caliper = cfg.caliper_multiplier * np.sqrt(
            np.mean([np.var(logit[overlap & (data.treatment == a)], ddof=1) for a in [0, 1]])
        )
    validate_pairs(pairs, d)
    check(len(pairs) >= cfg.minimum_pairs, "Too few baseline matches")
    used = ps.matching_weights(data, pairs).astype(bool)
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
    start = sv.add_months_to_days(d.Index.to_numpy(), lag)
    return np.select(
        [d.Stop <= start, (d[field] <= start) & (d[field] <= d.Death), d.Death <= start],
        [1, 2, 3],
        default=0,
    )


def effect(f, design, site, lag=12):
    check(len(f) > 0, "Empty risk set")
    result, _, curve = sv.analyze_frame(f, design, "matching", site, lag)
    check((f.Weight == 1).all(), "Unexpected weight")
    return result, curve


def adjusted(d, f):
    x = d.loc[f.SourceRow, list(sv.COVARIATES)].to_numpy(np.float64)
    sd = x.std(axis=0)
    use = np.isfinite(sd) & (sd > 1e-8)
    z = (x[:, use] - x[:, use].mean(axis=0)) / sd[use]
    names = ["Treatment", *np.array(sv.COVARIATES)[use]]
    fit = sv.fit_breslow_pair_cluster(
        f.TimeDays, f.CancerEvent, np.column_stack([f.Treatment, z]), f.Cluster, names
    )
    check(fit["converged"], "Adjusted model failed")
    return fit["rows"]


def controls(d, primary, design, add):
    """Recreate analysis 18 with each pair removed if either participant is ineligible."""
    rows = primary.SourceRow.to_numpy()
    start = sv.add_months_to_days(d.Index.to_numpy()[rows], 12)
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
            fr = sv.classify_followup(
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
        sv.add_months_to_days(x.Index, 12),
        x.End.to_numpy(),
        x.Primary.to_numpy(),
        x.Confirmed.to_numpy(),
        f.CancerEvent.to_numpy(bool),
        sv.NULL_DAY,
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
                model = sv.weighted_cox_binary(
                    y.TimeDays, y.CancerEvent, y.Treatment, y.Weight, y.Cluster
                )
                add("S08A", [{**inf, **{"Cox_" + k: v for k, v in model.items()}}])
    b = x[~t]
    lm = sv.add_months_to_days(b.Index, 12)
    naive = b.FirstUse.to_numpy() > lm
    add("S08C_support", [dict(Measure="No use through landmark", N=len(b), Count=naive.sum())])
    add(
        "S08C",
        medications.aj(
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
        medications.aj(
            "Recorded refill gap from index",
            b.Index,
            np.minimum(b.Stop, b.UnknownSupply),
            b.Death,
            b.Gap60,
        ),
    )
    for m in WINDOWS:
        for a in (1, 0):
            selected = (x.Treatment == a) & (x.End >= sv.add_months_to_days(x.Index, m))
            y = x.loc[selected, f"BMI{m}"]
            diff = medications.measured(y - x.loc[selected, "BMI0"])
            add(
                "S08D",
                [
                    dict(
                        Month=m,
                        Arm=a,
                        **medications.measured(y),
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
                    **medications.measured(y),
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
                        **medications.measured(y),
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
        return sv.matched_followup(pairs, data, fu, day, lag)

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
        smd, *_ = ps.arm_balance(data, mask, cfg.chunk_size)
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
    for lag in sv.LAGS:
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
        dates = sv.dense_event_days(fu, site, len(d))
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
        by_site["BH_q"] = sv.benjamini_hochberg(by_site.Cox_p_value)
    add("effects", by_site)
    controls(d, main, design, add)
    if sex != "all":
        return
    primary, _ = effect(main, design, "composite")
    alt, _ = effect(frame(d.Confirmed.to_numpy()), design, "confirmed_site")
    add("S12", [primary, alt])
    days = np.full(len(d), sv.NULL_DAY, np.int32)
    part = sites[sites.site.isin(NINE_SITES)]
    np.minimum.at(days, part.pos.to_numpy(np.int64), part.day.to_numpy(np.int32))
    restricted = sv.classify_followup(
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
    ci = bootstrap.analyze_frame(
        sv, main, design, "primary", cfg.bootstrap_reps, cfg.bootstrap_seed, 100
    )
    for row in ci:
        for a, k in [(1, "GLP1"), (0, "Comparator")]:
            row[k + "_at_risk"] = int(
                ((main.Treatment == a) & (main.TimeDays >= 365.25 * row["HorizonYears"])).sum()
            )
    add("Table_2", ci)


def run_design(design, cfg, out, folder=None, frozen=False, restrict_models=True):
    """Write only analytic summaries. Never put actual study outputs in version control."""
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
