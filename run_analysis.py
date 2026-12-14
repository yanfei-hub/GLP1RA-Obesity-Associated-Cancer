"""Run both study designs or redraw selected figures from an existing results folder."""

import argparse
import json
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from glp1ra_cancer.analysis import run_design
from glp1ra_cancer.inputs import DESIGNS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--demo", action="store_true", help="Generate and analyze synthetic data")
    m.add_argument("--input", type=Path, help="Root containing both design folders")
    m.add_argument(
        "--plot-only", action="store_true", help="Redraw from completed CSV summaries"
    )
    p.add_argument(
        "--out", required=True, type=Path, help="New folder, or existing for --plot-only"
    )
    p.add_argument(
        "--frozen",
        action="store_true",
        help="Read ordered baseline pairs and scores for each population",
    )
    p.add_argument(
        "--skip-restrictions",
        action="store_true",
        help="Omit the two restricted propensity score refits",
    )
    p.add_argument(
        "--config", type=Path, help="Study configuration (default: config/study.toml)"
    )
    plots = p.add_mutually_exclusive_group()
    plots.add_argument("--no-plots", action="store_true", help="Write only analysis summaries")
    plots.add_argument(
        "--figures",
        nargs="+",
        choices=["1", "2", "S1", "S2", "S3", "S4", "S5"],
        help="Select panels to write in PDF and PNG (default: all seven)",
    )
    args = p.parse_args()
    if args.frozen and not args.input:
        p.error("Use --frozen with --input")
    if args.plot_only:
        if args.no_plots or args.skip_restrictions or args.config:
            p.error("Use --plot-only with --out and optionally --figures")
        if not (args.out / "run.json").is_file():
            p.error("Point --out to a completed results folder containing run.json")
    else:
        cfg = SimpleNamespace(
            **tomllib.loads((args.config or ROOT / "config/study.toml").read_text())
        )
        if args.input:
            for design in DESIGNS:
                for name in ("cohort.csv", "diagnoses.csv"):
                    if not (args.input / design / name).is_file():
                        p.error(f"Missing input file {design}/{name}")
        if args.out.exists():
            p.error("Choose a new --out folder or use --plot-only to redraw existing results")
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        status = {
            "synthetic": args.demo,
            "configuration": vars(cfg),
            "pair_source": "supplied" if args.frozen else "refit",
            "restrictions": not args.skip_restrictions,
            "status": "incomplete",
        }
        record = args.out / "run.json"
        record.write_text(json.dumps(status, indent=2))
        print("Synthetic example" if args.demo else "Analysis of local CSV files", flush=True)
        for design in DESIGNS:
            print(f"Running {design}", flush=True)
            run_design(
                design,
                cfg,
                args.out / design,
                args.input / design if args.input else None,
                args.frozen,
                not args.skip_restrictions,
            )
        status["status"] = "analysis complete"
        record.write_text(json.dumps(status, indent=2))
        print(f"Analysis complete. Results in {args.out}", flush=True)
    if not args.no_plots:
        from glp1ra_cancer.figures import plot_all

        plot_all(args.out, args.figures)
        print(f"PDF and PNG figures in {args.out / 'figures'}", flush=True)


if __name__ == "__main__":
    main()
