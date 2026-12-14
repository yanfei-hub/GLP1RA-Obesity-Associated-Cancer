"""Small deterministic fixtures with known results, independent of any source data."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from glp1ra_cancer import analysis as a
from glp1ra_cancer import bootstrap as b
from glp1ra_cancer import matching as m
from glp1ra_cancer import survival as s
from glp1ra_cancer.components import LATER, TIED, TOTAL, count_sites
from glp1ra_cancer.inputs import as_days, confirm
from glp1ra_cancer.products import product

N = s.NULL_DAY


def test_confirmation_boundary_and_composites():
    x = pd.DataFrame(
        [
            (0, "liver", 2),
            (0, "liver", 31),
            (0, "kidney", 50),
            (0, "kidney", 80),
            (1, "thyroid", 20),
            (1, "thyroid", 20),
            (1, "liver", 80),
            (2, "liver", 8),
            (2, "liver", 37),
            (2, "liver", 38),
        ],
        columns=["pos", "site", "day"],
    )
    old, new, sites = confirm(x, 4)
    assert list(old) == [2, N, 8, N] and list(new) == [50, N, 8, N]
    assert sites.site.tolist() == ["kidney", "liver"]


def test_empty_diagnoses():
    empty = pd.DataFrame(columns=["pos", "site", "day"])
    assert (confirm(empty, 3)[0] == N).all()


def test_common_cutoff_after_individual_followup():
    # Confirmation at 120 can establish an earlier event, although observation ended at 100.
    x = pd.DataFrame([(0, "liver", 85), (0, "liver", 120)], columns=["pos", "site", "day"])
    assert confirm(x[x.day <= 119], 1)[0][0] == N
    assert confirm(x, 1)[0][0] == 85
    assert classify([85], [100], [93]).EventType.tolist() == [1]


def test_calendar_month_ends():
    values = s.to_day(["2020-02-29", "2019-08-31", None])
    assert s.add_months_to_days(values, 12)[0] == s.to_day(["2021-02-28"])[0]
    assert s.add_months_to_days(values, 6)[1] == values[0]
    assert s.add_months_to_days(values, 6)[2] == N


def classify(day, end, death):
    n = len(end)
    ar = np.arange(n)
    fu = s.FollowupData(np.zeros(n, int), np.array(end), np.array(death), {})
    return s.classify_followup(ar, ar % 2, np.ones(n), ar, fu, np.array(day), 0)


def test_same_day_death_and_administrative_boundaries():
    f = classify(
        [10, 10, 10, 11, 0, N, N], [10, 20, 20, 10, 30, 50, 0], [10, 9, 30, 11, 20, 20, N]
    )
    assert list(f.EventType) == [1, 2, 1, 0, 2]
    assert list(f.TimeDays) == [10, 9, 10, 10, 20]
    assert (f.Weight == 1).all()


def test_landmark_reapplication_preserves_pairs():
    d = SimpleNamespace(n=4, treatment=np.array([1, 1, 0, 0]))
    pairs = pd.DataFrame(
        dict(PairId=[4, 7], TreatedSourceRow=[0, 1], ComparatorSourceRow=[2, 3])
    )
    fu = s.FollowupData(np.zeros(4, int), np.full(4, 900), np.full(4, N), {})
    f = s.matched_followup(pairs, d, fu, np.array([365, N, N, 700]), 12)
    g = s.matched_followup(pairs, d, fu, np.array([400, N, N, 700]), 12)
    assert f.Cluster.tolist() == [7, 7]
    assert g.Cluster.tolist() == [4, 7, 4, 7]
    assert g.TimeDays.iloc[0] == 35


def test_exclusion_precedence():
    d = pd.DataFrame(
        dict(
            Index=[0] * 4,
            Stop=[30, 400, 400, 400],
            Death=[12, 100, 99, N],
            Primary=[11, 100, 100, N],
        )
    )
    assert a.eligibility(d, 12).tolist() == [1, 2, 3, 0]


def test_empirical_overlap():
    score = np.array([0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5])
    keep, q = m.overlap_region(score, np.repeat([1, 0], 4), 0.1)
    assert q["overlap_lower"] == pytest.approx(0.23)
    assert q["overlap_upper"] == pytest.approx(0.37)
    assert np.flatnonzero(keep).tolist() == [2, 5]


def test_match_ties_and_no_replacement():
    t, c = m.match_one_stratum_best_first(
        np.array([0, 1, 2]),
        np.array([3, 4]),
        np.array([0.0, 0.0, 2.0, -0.125, 0.125]),
        0.125,
        np.random.default_rng(3),
    )
    assert c == [3, 4] and set(t) == {0, 1}
    d = pd.DataFrame(dict(Treatment=[1, 1, 0, 0], Stratum=[5, 6, 5, 6]))
    p = pd.DataFrame(dict(PairId=[1, 2], TreatedSourceRow=[0, 1], ComparatorSourceRow=[2, 3]))
    a.validate_pairs(p, d)
    for seq in [[2, 2], [3, 2], [2, -1]]:
        with pytest.raises(RuntimeError):
            a.validate_pairs(p.assign(ComparatorSourceRow=seq), d)


def test_death_competes_and_censors_stay_at_risk_on_event_day():
    d = pd.DataFrame(
        dict(TimeDays=[1, 2, 2, 3], Treatment=1, EventType=[2, 1, 0, 1], Weight=1.0)
    )
    z, _ = s.weighted_cif_at_horizons(d, [1])
    assert z.iloc[0].AalenJohansenCIF == pytest.approx(0.75)
    assert z.iloc[0].KMCumulativeIncidence == pytest.approx(1)


def test_bootstrap_weights_match_explicit_pair_duplication():
    d = pd.DataFrame(
        dict(
            TimeDays=[1, 2, 3, 4, 5, 6],
            Treatment=[1, 1, 1, 0, 0, 0],
            Cluster=[9, 5, 3, 9, 5, 3],
            Weight=1.0,
            EventType=[1, 0, 2, 2, 1, 0],
        )
    )
    _, arms = b.prepare(d)
    w = np.array([0.0, 1.0, 2.0])
    expanded = d.loc[d.index.repeat([2, 1, 0, 2, 1, 0])]
    out, _ = s.weighted_cif_at_horizons(expanded, [3, 5])
    for data, arm in zip(arms, ["glp1ra", "comparator"]):
        np.testing.assert_allclose(
            b.risk_at_horizons(*data, w), out[out.Arm == arm].AalenJohansenCIF
        )
    with pytest.raises(RuntimeError):
        b.prepare(d.iloc[:-1])


def test_cox_against_independent_multivariable_solver():
    rng = np.random.default_rng(6)
    time = rng.integers(1, 40, 400)
    arm = np.tile([1, 0], 200)
    pair = np.repeat(np.arange(200), 2)
    event = rng.integers(0, 2, 400)
    u = s.weighted_cox_binary(time, event, arm, np.ones(len(time)), pair)
    v = s.fit_breslow_pair_cluster(time, event, arm[:, None], pair, ["Treatment"])["rows"][0]
    assert u["hr"] == pytest.approx(v["HR"], abs=1e-8)
    assert u["robust_se"] == pytest.approx(v["RobustSE"], abs=1e-8)


def test_component_accounting():
    x = pd.DataFrame(
        [(0, "thyroid", 4), (0, "kidney", 4), (1, "kidney", 6), (2, "liver", 5)],
        columns=["pos", "site", "day"],
    )
    out = count_sites(
        x,
        np.array([1, 1, 0]),
        np.zeros(3),
        np.full(3, 9),
        np.array([4, 5, 5]),
        np.array([4, 6, 5]),
        np.ones(3, bool),
        N,
    )
    assert out[1][TIED][1] == out[1][LATER][1] == 1
    assert out[1][TOTAL][1] == 2 and out[0]["liver"] == (1, 1)


def test_multiple_testing():
    np.testing.assert_allclose(
        s.benjamini_hochberg(pd.Series([0.02, 0.001, 0.1, np.nan])),
        [0.03, 0.003, 0.1, np.nan],
        equal_nan=True,
    )


def test_no_free_text_in_products():
    assert product("liraglutide", "Saxenda") == "Saxenda"
    assert product("semaglutide", "unknown token") == "Other recorded product"
    with pytest.raises(ValueError):
        as_days(pd.Series(["2020-02-31"]))


def test_supplied_pair_replay_and_local_csv(tmp_path):
    import tomllib
    from pathlib import Path

    from glp1ra_cancer.inputs import load_folder, prepare
    from glp1ra_cancer.synthetic import simulate

    cfg = SimpleNamespace(
        **tomllib.loads((Path(__file__).resolve().parents[1] / "config/study.toml").read_text())
    )
    cfg.simulation_n = 7200
    design = "active_aom"
    raw, dx = simulate(design, cfg)
    raw.to_csv(tmp_path / "cohort.csv", index=False)
    dx.to_csv(tmp_path / "diagnoses.csv", index=False)
    d, _ = prepare(*load_folder(tmp_path), design, cfg)
    data, score, pairs, used, _, _ = a.baseline(
        d, "all", design, "base", cfg, tmp_path / "fit", None
    )
    pd.DataFrame(dict(Row=d.Row, PS=score)).to_csv(tmp_path / "scores_all.csv", index=False)
    saved = pd.DataFrame(
        dict(
            Treated=d.Row.to_numpy()[pairs.TreatedSourceRow],
            Comparator=d.Row.to_numpy()[pairs.ComparatorSourceRow],
        )
    )
    saved.to_csv(tmp_path / "pairs_all.csv", index=False)
    replay = a.baseline(d, "all", design, "base", cfg, tmp_path / "replay", tmp_path)
    np.testing.assert_array_equal(used, replay[3])
    pd.testing.assert_frame_equal(pairs[replay[2].columns], replay[2])
    saved.loc[0, "Treated"] = saved.loc[1, "Treated"]
    saved.to_csv(tmp_path / "pairs_all.csv", index=False)
    with pytest.raises(RuntimeError, match="Reuse"):
        a.baseline(d, "all", design, "base", cfg, tmp_path / "bad", tmp_path)
