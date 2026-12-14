"""Full end-to-end demo with no external data or network access."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from glp1ra_cancer.inputs import DESIGNS


@pytest.mark.integration
def test_full_example(tmp_path):
    root = Path(__file__).resolve().parents[1]
    result = tmp_path / "demo"
    subprocess.run(
        [sys.executable, str(root / "run_analysis.py"), "--demo", "--out", str(result)],
        check=True,
    )
    record = json.loads((result / "run.json").read_text())
    assert record["synthetic"] and record["status"] == "analysis complete"
    for des in DESIGNS:
        folder = result / des

        def read(k):
            return pd.read_csv(folder / f"{k}.csv")

        # Software regression targets from the historical estimator on artificial rows.
        expected = {
            "active_aom": [8121, 4382, 3528, 4792, 6566],
            "nonuser_benchmark": [8065, 4397, 3485, 6237, 6422],
        }
        flow = read("S09A")
        assert flow.loc[flow.Arm == 1, "Matched"].tolist() == expected[des]
        r = read("S12")
        assert r.CancerSite.tolist() == ["composite", "confirmed_site"]
        assert r.Glp1raPatients.iloc[1] >= r.Glp1raPatients.iloc[0]
        assert read("S06").N.nunique() == 1
        assert read("Table_2").BootstrapReplications.tolist() == [500, 500]
        assert len(read("Table_1")) == 39
        np.testing.assert_allclose(
            read("Table_2").RD_per1000,
            1000 * r.loc[0, ["AJRiskDifference3Y", "AJRiskDifference5Y"]].to_numpy(float),
            atol=1e-10,
        )
        for k in ["S05B", "products_sensitivity"]:
            assert read(k).CancerSite.iloc[0] == "confirmed_site"
        assert len(read("S07A")) == 12
        f = read("S10")
        assert (
            f.BaselineMatched
            == f[["Observation", "Cancer", "Death", "PartnerOnly", "Retained"]].sum(axis=1)
        ).all()
        assert (read("S04").SMD.abs() >= 0).all()
        for path in folder.glob("*.csv"):
            assert not {"Row", "FoldKey", "PairId", "SourceRow", "Product", "Index"} & set(
                pd.read_csv(path, nrows=0).columns
            )
    for ext in ["pdf", "png"]:
        images = list((result / "figures").glob("*." + ext))
        assert len(images) == 7 and all(f.stat().st_size > 3000 for f in images)

    # A single-panel redraw requires only its own summary CSVs and the manifest.
    subset = tmp_path / "summary_only"
    subset.mkdir()
    (subset / "run.json").write_text(json.dumps(record))
    for design in DESIGNS:
        (subset / design).mkdir()
        source = result / design / "S08D.csv"
        (subset / design / source.name).write_bytes(source.read_bytes())
    subprocess.run(
        [
            sys.executable,
            str(root / "run_analysis.py"),
            "--plot-only",
            "--out",
            str(subset),
            "--figures",
            "S5",
        ],
        check=True,
    )
    assert {p.name for p in (subset / "figures").iterdir()} == {
        "Figure_S5.pdf",
        "Figure_S5.png",
    }
    assert (subset / "figures/Figure_S5.png").read_bytes() == (
        result / "figures/Figure_S5.png"
    ).read_bytes()


@pytest.mark.parametrize(
    "options",
    [
        ["--demo", "--figures", "S8"],
        ["--demo", "--no-plots", "--figures", "1"],
        ["--plot-only", "--no-plots"],
        ["--input", "nonexistent"],
    ],
)
def test_invalid_cli(tmp_path, options):
    script = Path(__file__).resolve().parents[1] / "run_analysis.py"
    destination = tmp_path / "results"
    command = [sys.executable, str(script), *options, "--out", str(destination)]
    test = subprocess.run(command, capture_output=True, text=True)
    assert test.returncode == 2 and "error:" in test.stderr
    assert not destination.exists()
