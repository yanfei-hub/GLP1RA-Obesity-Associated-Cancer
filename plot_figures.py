"""Render manuscript figures using the design-specific summary tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

BREAST = "postmenopausal_breast_age50_proxy"
DESIGNS = ("active_aom", "nonuser_benchmark")
SEXES = ("all", "female", "male")

ACTIVE, NON = DESIGNS
LABEL = {ACTIVE: "Alternative AOM", NON: "Nonuse"}
COLOR = {ACTIVE: "#C7551D", NON: "#186FA5"}
POPS = ["Overall", "Women", "Men"]
TEAL = "#116B61"
BROWN = "#934F27"
INC = "#F8E3A2"
DEC = "#DDEACF"
SITES_DISPLAY = {
    "composite": "Overall obesity-\nassociated cancer",
    "thyroid": "Thyroid cancer",
    "colorectal": "Colorectal cancer",
    "pancreatic": "Pancreatic cancer",
    "liver": "Liver cancer",
    "kidney": "Kidney cancer",
    "gallbladder": "Gallbladder cancer",
    "esophageal_adenocarcinoma_proxy": "Esophageal\ncancer proxy",
    "upper_stomach_proxy": "Gastric cardia cancer",
    "multiple_myeloma": "Multiple myeloma",
    "meningioma": "Meningioma",
    "endometrial": "Endometrial cancer",
    "ovarian": "Ovarian cancer",
    BREAST: "Postmenopausal\nbreast cancer",
    "heading": "Control outcomes",
    "Gallstones": "Gallbladder disease\n(positive)",
    "Skin": "Nonmelanoma skin cancer\n(negative)",
}


def forest_scale(ax, limits, ticks, labels):
    ax.set_xscale("log")
    ax.set_xlim(*limits)
    ax.set_xticks(ticks, labels)
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.tick_params(length=0, pad=4)
    ax.set_yticks([])
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#87919b")
    ax.axvline(1, color="#72777b", lw=0.9, ls=(0, (2, 2)), zorder=1)


def point(ax, row, y, color, site=False):
    if row.Cox_status != "ok":
        ax.text(1, y, "NE", ha="center", va="center")
        return
    lo, hi = (
        (row.BonferroniLow, row.BonferroniHigh)
        if site
        else (row.Cox_ci_lower, row.Cox_ci_upper)
    )
    h = row.Cox_hr
    if not 0 < lo <= h <= hi:
        raise ValueError("Invalid confidence limits")
    sig = lo > 1 or hi < 1
    if sig:
        ax.fill_betweenx(
            [y - 0.30, y + 0.30], lo, hi, color=INC if lo > 1 else DEC, lw=0, zorder=0.6
        )
    left, right = ax.get_xlim()
    ax.hlines(y, lo, hi, color=color, lw=1.45, zorder=2)
    for val in [lo, hi]:
        if left <= val <= right:
            ax.vlines(val, y - 0.14, y + 0.14, color=color, lw=1.15)
        else:
            ax.plot(
                left if val < left else right,
                y,
                "<" if val < left else ">",
                color=color,
                ms=4,
                clip_on=False,
            )
    if left <= h <= right:
        ax.plot(h, y, "o", mec=color, mfc=color if sig else "white", ms=4.7, mew=1.4, zorder=3)


def legend(fig):
    fig.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color="#384755", label="CI excludes 1"),
            Line2D(
                [], [], marker="o", ls="", color="#384755", mfc="white", label="CI includes 1"
            ),
            Patch(color=INC, label="Significant increase"),
            Patch(color=DEC, label="Significant decrease"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.53, 0.022),
        ncol=4,
        frameon=False,
    )


# %% Figure 1. Cancer and control outcomes


def figure_1(effects, controls):
    data = pd.concat(
        [effects[effects.LagMonths == 12], controls[controls.Definition == "diagnosis"]]
    )
    fig = plt.figure(figsize=(14.5, 9.4))
    for j, pop in enumerate(SEXES):
        x0 = 0.213 + j * 0.265
        fig.text(x0 + 0.122, 0.97, POPS[j], ha="center", weight="bold", size=14)
        fig.add_artist(
            Line2D([x0, x0 + 0.244], [0.961, 0.961], color="#626972", transform=fig.transFigure)
        )
        for k, des in enumerate([NON, ACTIVE]):
            ax = fig.add_axes([x0 + k * 0.127, 0.153, 0.117, 0.77])
            ax.set_title(LABEL[des], color=COLOR[des], weight="bold", size=12)
            group = data[(data.Design == des) & (data.Population == pop)]
            forest_scale(ax, (0.25, 2.2), [0.5, 1, 2], ["0.5", "1.0", "2.0"])
            ax.set_ylim(-0.55, 16.55)
            for i, (key, label) in enumerate(SITES_DISPLAY.items()):
                y = 16 - i
                if i % 2:
                    ax.axhspan(y - 0.5, y + 0.5, color="#F5F7F9", zorder=0)
                if not (j or k):
                    ax.text(
                        -0.045,
                        y,
                        label,
                        ha="right",
                        va="center",
                        size=10.6,
                        linespacing=0.99,
                        weight="bold" if key in ["composite", "heading"] else "normal",
                        transform=ax.get_yaxis_transform(),
                    )
                if key == "heading":
                    ax.axhline(y + 0.5, color="#818A94", lw=0.8)
                    continue
                g = group[group.CancerSite == key]
                if len(g) == 1:
                    point(
                        ax,
                        g.iloc[0],
                        y,
                        COLOR[des],
                        key not in ["composite", "Skin", "Gallstones"],
                    )
                elif not (
                    pop == "male" and key in {BREAST, "endometrial", "ovarian"} and g.empty
                ):
                    raise ValueError(f"Unexpected estimate count for {key}, {pop}, {des}")
    fig.text(0.6, 0.096, "Hazard ratio (log scale)", ha="center", size=12)
    legend(fig)
    return fig


# %% Figure 2. Alternative landmarks


def figure_2(effects):
    fig = plt.figure(figsize=(14, 5.2))
    for k, des in enumerate([NON, ACTIVE]):
        x0 = 0.105 + k * 0.46
        fig.text(
            x0 + 0.202, 0.93, LABEL[des], color=COLOR[des], weight="bold", ha="center", size=14
        )
        fig.add_artist(
            Line2D(
                [x0, x0 + 0.407],
                [0.908, 0.908],
                color=COLOR[des],
                lw=2,
                transform=fig.transFigure,
            )
        )
        for j, lag in enumerate([0, 6, 12]):
            ax = fig.add_axes([x0 + j * 0.14, 0.245, 0.127, 0.59])
            forest_scale(ax, (0.80, 1.27), [0.85, 1, 1.2], ["0.85", "1.00", "1.20"])
            ax.set_ylim(-0.55, 2.55)
            ax.set_title(f"{lag} mo", color=COLOR[des], weight="bold")
            for i, pop in enumerate(SEXES):
                if not (j or k):
                    ax.text(
                        -0.10,
                        2 - i,
                        POPS[i],
                        ha="right",
                        va="center",
                        transform=ax.get_yaxis_transform(),
                        weight="bold",
                        size=12,
                    )
                row = effects[
                    (effects.Design == des)
                    & (effects.Population == pop)
                    & (effects.CancerSite == "composite")
                    & (effects.LagMonths == lag)
                ].iloc[0]
                point(ax, row, 2 - i, COLOR[des])
    fig.text(0.54, 0.13, "Hazard ratio (log scale)", ha="center", size=12)
    legend(fig)
    return fig


# %% Figure S1. Cohort selection


def figure_s1(flow):
    fig = plt.figure(figsize=(13, 7))
    fig.text(0.035, 0.92, "A    Treatment strategies and follow-up", size=14, weight="bold")
    fig.text(0.035, 0.62, "B    Eligibility and timing", size=14, weight="bold")
    fig.text(0.035, 0.36, "C    Analytic cohorts", size=14, weight="bold")
    for j, des in enumerate([NON, ACTIVE]):
        x = 0.035 + 0.48 * j
        color = COLOR[des]
        fig.text(x, 0.84, LABEL[des], color=color, weight="bold", size=13)
        comp = (
            "a sampled eligible date with no study drug initiation"
            if des == NON
            else "initiation of an alternative anti-obesity medication"
        )
        fig.text(
            x,
            0.72,
            "GLP-1RA initiation compared with\n"
            + comp
            + ".\nFollow-up begins after the specified landmark.",
            size=11,
            linespacing=1.4,
        )
        g = flow[(flow.Population == "all") & (flow.Design == des)]
        rows = []
        for lag in [0, 6, 12]:
            a = g[g.Months == lag].set_index("Arm")
            rows.append(
                [
                    str(lag) + " mo",
                    *[f"{int(a.at[i, 'IndividuallyEligible']):,}" for i in (1, 0)],
                    f"{int(a.at[1, 'Retained']):,}",
                    f"{int(a.at[1, 'Events']):,} / {int(a.at[0, 'Events']):,}",
                ]
            )
        ax = fig.add_axes([x, 0.074, 0.45, 0.247])
        ax.axis("off")
        table = ax.table(
            cellText=rows,
            colLabels=[
                "Start",
                "Eligible\nGLP-1RA",
                "Eligible\ncomparator",
                "Retained\npairs",
                "Events\nGLP-1RA / ref.",
            ],
            cellLoc="center",
            colWidths=[0.12, 0.2, 0.2, 0.18, 0.30],
            bbox=[0, 0, 1, 1],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        for (r, c), cell in table.get_celld().items():
            cell.set_edgecolor("white")
            cell.set_facecolor(color if not r else "#eef2f5" if r % 2 else "#f7f9fa")
            if not r:
                cell.set_text_props(color="white", weight="bold")
    for i, (title, body) in enumerate(
        [
            ("Study entry", "Adults with obesity and\n12 months of prior history"),
            ("Exclusions", "Prior malignancy, type 2 diabetes\nor recent study medication"),
            ("Baseline matching", "Match within calendar quarter\nusing the propensity score"),
            ("Complete pairs", "Both alive, observable and\ncancer-free through entry"),
        ]
    ):
        x = 0.036 + 0.239 * i
        fig.text(x, 0.545, title, size=12, weight="bold", color="#29425A")
        fig.text(x, 0.465, body, size=10.5, linespacing=1.4)
    return fig


# %% Figure S2. Propensity score overlap


def figure_s2(hist, qc):
    fig = plt.figure(figsize=(11, 9.8))
    for j, des in enumerate([NON, ACTIVE]):
        for i, phase in enumerate(["Baseline", "Matched"]):
            ax = fig.add_axes([0.105 + j * 0.47, 0.69 - i * 0.29, 0.368, 0.194])
            g = hist[(hist.Design == des) & (hist.Phase == phase)]
            for a, lab, col in [(1, "GLP-1RA", "#B94F2F"), (0, "Comparator", "#3C7193")]:
                z = g[g.Arm == a]
                edges = np.r_[z.Left, z.Right.iloc[-1]]
                ax.stairs(z.Density, edges, color=col, label=lab)
                ax.stairs(z.Density, edges, color=col, alpha=0.24, fill=True)
            ax.set_title(LABEL[des], weight="bold")
            ax.set_xlabel("Logit propensity score")
            if j == 0:
                ax.set_ylabel(
                    ("A   Before matching" if not i else "B   After matching") + "\nDensity"
                )
            if not i and not j:
                ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0.51, 1.16), frameon=False)
    ax = fig.add_axes([0.27, 0.122, 0.67, 0.177])
    q = qc[(qc.Population == "all") & (qc.Variant == "base")].sort_values(
        ["Design", "Arm"], ascending=False
    )
    left = np.zeros(len(q))
    for name, col, lab in [
        ("Outside", "#56657B", "Outside overlap"),
        ("Unmatched", "#D3DCE6", "Within overlap, unmatched"),
        ("Matched", "#236E60", "Matched"),
    ]:
        prop = 100 * q[name].to_numpy() / q.Baseline.to_numpy()
        ax.barh(np.arange(len(q)), prop, left=left, color=col, height=0.65, label=lab)
        for j, v in enumerate(prop):
            if v > 3.8:
                ax.text(
                    left[j] + v / 2,
                    j,
                    f"{v:.1f}",
                    va="center",
                    ha="center",
                    color="#1a2936" if name == "Unmatched" else "white",
                    size=9,
                )
        left += prop
    ax.set_yticks(
        range(len(q)),
        [
            LABEL[r.Design] + ", " + ("GLP-1RA" if r.Arm else "comparator")
            for r in q.itertuples()
        ],
    )
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Participants in each baseline group (%)")
    ax.legend(
        ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.30), fontsize=9
    )
    fig.text(0.03, 0.305, "C    Baseline matching outcomes", weight="bold", size=12)
    return fig


# %% Figure S3. Cumulative incidence


def figure_s3(curve, ci):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), sharey=True)
    fig.subplots_adjust(bottom=0.25, top=0.89, left=0.09, right=0.98, wspace=0.09)
    for j, des in enumerate([NON, ACTIVE]):
        ax = axes[j]
        ax.set_title("AB"[j] + "    " + LABEL[des], loc="left", weight="bold")
        for arm, lab, col, prefix in [
            ("glp1ra", "GLP-1RA", "#C44E27", "GLP1"),
            ("comparator", "Comparator", COLOR[NON], "Comparator"),
        ]:
            g = curve[
                (curve.Design == des)
                & (curve.Arm == arm)
                & (curve.Population == "all")
                & (curve.Day < 5 * 365.25)
            ]
            z = ci[ci.Design == des].set_index("HorizonYears")
            xx = np.r_[g.Day / 365.25, 3.0, 5.0]
            yy = np.r_[
                100 * g.AalenJohansenCIF,
                z.at[3, prefix + "_CIF_percent"],
                z.at[5, prefix + "_CIF_percent"],
            ]
            order = np.argsort(xx)
            ax.step(xx[order], yy[order], where="post", label=lab, color=col, lw=1.6)
        for i, y in enumerate([3, 5]):
            ax.text(
                0.04,
                0.91 - i * 0.075,
                f"{y} y   {z.at[y, 'GLP1_CIF_percent']:.3f}% vs {z.at[y, 'Comparator_CIF_percent']:.3f}%",
                transform=ax.transAxes,
            )
        ax.set_xlim(0, 5)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Years since the 12-month landmark")
    axes[0].set_ylabel("Cumulative incidence (%)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.045),
        ncol=2,
        frameon=False,
    )
    return fig


# %% Figure S4. Control outcome definitions


def figure_s4(controls):
    """Diagnosis-only and expanded exclusions. Use unrounded estimates when available."""
    fig = plt.figure(figsize=(13, 6.5))
    ax = fig.add_axes([0.29, 0.245, 0.48, 0.675])
    x = controls[controls.Population == "all"]
    ax.axvline(1, color="#999", linestyle=(0, (1, 3)))
    ax.set_ylim(-0.8, 4.6)
    ax.set_yticks([])
    ax.spines[["left", "right", "top"]].set_visible(False)
    lower = min(0.86, x.Cox_ci_lower.min() - 0.025)
    upper = max(1.215, x.Cox_ci_upper.max() + 0.02)
    ax.set_xlim(lower, upper)
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    ax.set_xlabel("Cause-specific hazard ratio (95% CI)", labelpad=10, size=13)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=8))
    for j, des in enumerate(DESIGNS):
        y0 = 4 - j * 2.9
        xy = ax.get_yaxis_transform()
        ax.text(
            -0.58,
            y0 + 0.51,
            "GLP-1RA vs alternative AOM initiation"
            if not j
            else "GLP-1RA initiation vs nonuse",
            transform=xy,
            weight="bold",
            size=14,
        )
        if j == 0:
            ax.text(1.07, y0 + 0.51, "HR (95% CI)", transform=xy, weight="bold", size=14)
        for i, key in enumerate(["Skin", "Gallstones"]):
            y = y0 - i * 1.1
            ax.text(
                -0.55,
                y,
                ["Nonmelanoma skin cancer", "Gallbladder disease"][i],
                transform=xy,
                va="center",
                size=12,
            )
            for k, definition in enumerate(["diagnosis", "expanded"]):
                r = x[
                    (x.Design == des) & (x.CancerSite == key) & (x.Definition == definition)
                ].iloc[0]
                h, lower_ci, u = r.Cox_hr, r.Cox_ci_lower, r.Cox_ci_upper
                pos = y + 0.19 - 0.38 * k
                color = ["#546A7A", "#12786D"][k]
                if np.isfinite([h, lower_ci, u]).all():
                    ax.errorbar(
                        h,
                        pos,
                        xerr=[[h - lower_ci], [u - h]],
                        fmt=["o", "s"][k],
                        ms=8,
                        mew=2,
                        mfc=color if k else "white",
                        color=color,
                        lw=2,
                        capsize=4,
                        label=(
                            ["Diagnosis-only exclusion", "Expanded exclusion"][k]
                            if not i and not j
                            else None
                        ),
                    )
                    val = f"{h:.3f} ({lower_ci:.3f}, {u:.3f})"
                else:
                    val = "NE"
                ax.text(1.07, pos, val, transform=xy, va="center", size=12.5)
    fig.legend(
        loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.51, 0.024), fontsize=13
    )
    return fig


# %% Figure S5. Change in BMI


def figure_s5(bmi):
    fig, axes = plt.subplots(1, 2, figsize=(12.7, 6), sharey=True)
    fig.subplots_adjust(left=0.095, right=0.995, top=0.905, bottom=0.235, wspace=0.10)
    for j, des in enumerate(DESIGNS):
        ax = axes[j]
        ax.set_title(
            ["A    Active-comparator design", "B    Nonuser design"][j],
            loc="left",
            pad=12,
            size=15,
        )
        ax.axhline(0, color="#909090", lw=1)
        for a, c, m, ls in [(1, TEAL, "o", "-"), (0, BROWN, "s", (0, (4, 2)))]:
            g = bmi[(bmi.Design == des) & (bmi.Arm == a) & (bmi.Month > 0)].sort_values("Month")
            ax.plot(
                g.Month,
                g.Change,
                color=c,
                lw=2.6,
                ls=ls,
                marker=m,
                ms=7,
                mec="white",
                mew=0.55,
                label="GLP-1RA" if a else ["Alternative AOM", "Nonusers"][j],
            )
        ax.set_xticks([6, 12, 24, 36, 48, 60, 72])
        ax.tick_params(labelsize=12)
        ax.set_xlabel("Months from index", size=14)
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=13
        )
    bottom, top = axes[0].get_ylim()
    axes[0].set_ylim(min(bottom, -2.65), max(top, 0.25))
    axes[0].set_ylabel("Median within-person BMI change (kg/m²)", size=14)
    return fig


def plot_all(root: Path, selected: list[str] | None = None):
    record = root / "run.json"
    meta = json.loads(record.read_text()) if record.is_file() else {}
    if meta.get("status", "analysis complete") != "analysis complete":
        raise ValueError("Results are incomplete")

    def read(stem):
        return pd.concat(
            [pd.read_csv(root / d / (stem + ".csv")) for d in DESIGNS], ignore_index=True
        )

    loc = root / "figures"
    loc.mkdir(exist_ok=True)
    with plt.rc_context(
        {
            "font.family": "DejaVu Serif",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    ):
        for name, fn, args in [
            ("Figure_1", figure_1, ["effects", "S07A"]),
            ("Figure_2", figure_2, ["effects"]),
            ("Figure_S1", figure_s1, ["S10"]),
            ("Figure_S2", figure_s2, ["ps_histogram", "S09A"]),
            ("Figure_S3", figure_s3, ["cif", "Table_2"]),
            ("Figure_S4", figure_s4, ["S07A"]),
            ("Figure_S5", figure_s5, ["S08D"]),
        ]:
            if selected is not None and name.removeprefix("Figure_") not in selected:
                continue
            print(f"Rendering {name}", flush=True)
            fig = fn(*(read(x) for x in args))
            if meta.get("synthetic"):
                fig.text(
                    0.012,
                    0.008,
                    "Simulated example",
                    color="#864129",
                    size=8,
                )
            for ext in ["pdf", "png"]:
                fig.savefig(
                    loc / (name + "." + ext), dpi=320, bbox_inches="tight", pad_inches=0.1
                )
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Analysis results folder")
    parser.add_argument(
        "--figures",
        nargs="+",
        choices=["1", "2", "S1", "S2", "S3", "S4", "S5"],
        help="Figure numbers to draw (default: all seven)",
    )
    args = parser.parse_args()
    if not args.input.is_dir():
        parser.error("Provide the folder containing both designs' summaries")
    plot_all(args.input, args.figures)
    print(f"Figures saved in {args.input / 'figures'}")


if __name__ == "__main__":
    main()
