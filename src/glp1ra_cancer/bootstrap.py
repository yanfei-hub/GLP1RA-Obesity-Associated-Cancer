"""Whole-pair resampling and independent daily AJ calculation from analysis 08."""

from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__).info
HORIZONS = (3, 5)


def prepare(frame):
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


def risk_at_horizons(t, e, k, pair_weight, horizons=HORIZONS):
    """AJ cumulative incidence at fixed horizons via exact daily event sums.

    All original TimeDays from v6 are integer-valued. At each exact event day,
    at-risk patients include events and censors at the same time (v6 convention).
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


def analyze_frame(mod, frame, design, date_scenario, reps, seed, log_every):
    npairs, byarm = prepare(frame)
    g_n = int(frame.loc[frame.Treatment.eq(1), "CancerEvent"].sum())
    c_n = int(frame.loc[frame.Treatment.eq(0), "CancerEvent"].sum())
    ones = np.ones(npairs, dtype=np.float64)
    point = np.vstack([risk_at_horizons(*x, ones) for x in byarm])
    # Point-estimate reproduction with the actual original v6 AJ implementation.
    actual, _ = mod.weighted_cif_at_horizons(frame, tuple(float(x) for x in HORIZONS))
    for a, label in ((0, "glp1ra"), (1, "comparator")):
        for j, year in enumerate(HORIZONS):
            expected = float(
                actual.loc[
                    (actual.Arm == label) & (actual.HorizonYears == float(year)),
                    "AalenJohansenCIF",
                ].iloc[0]
            )
            if abs(point[a, j] - expected) > 1e-10:
                raise RuntimeError(
                    f"Fast AJ does not match original v6 for {label}/{year}y: "
                    f"{point[a, j]:.12f} vs {expected:.12f}"
                )
    log("Daily AJ agrees with the original estimator")
    log(
        f"{design} [{date_scenario}]: fixed matched pairs {npairs:,}, cancer events G/C {g_n:,}/{c_n:,}"
    )
    for j, y in enumerate(HORIZONS):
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
    for j, year in enumerate(HORIZONS):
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
            "Method": "Fixed-pair nonparametric bootstrap; original v6 AJ; death competing",
            "CI_condition": "Conditional on observed matched pairs; no rematching or PS refitting",
        }
        output.append(item)
        log(
            f"{year}y CIF GLP1 {100 * g:.5f}% [{100 * gl:.5f}, {100 * gu:.5f}]; "
            f"Comparator {100 * c:.5f}% [{100 * cl:.5f}, {100 * cu:.5f}]; "
            f"RD/1000 {1000 * (g - c):+.5f} [{1000 * dl:+.5f}, {1000 * du:+.5f}]"
        )
    return output
