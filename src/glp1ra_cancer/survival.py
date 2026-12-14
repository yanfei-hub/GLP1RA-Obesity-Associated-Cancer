"""Original cause-specific Cox, pair-cluster variance and competing risks."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .matching import DesignData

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
        raise ValueError("TimeDays must be integer days as in original v6")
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
