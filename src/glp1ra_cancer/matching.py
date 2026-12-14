"""Baseline propensity estimation, matching and balance from the study analysis."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

log = logging.getLogger(__name__).info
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
    logit-score pairwise distances used by the original v6 matching algorithm.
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
