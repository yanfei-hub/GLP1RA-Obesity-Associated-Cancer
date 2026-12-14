"""Confirmed cancer sites and attribution on the original landmark pairs."""

from __future__ import annotations

import numpy as np

SITES = {
    "colorectal": "Colorectal",
    "pancreatic": "Pancreatic",
    "liver": "Primary liver",
    "gallbladder": "Gallbladder cancer",
    "esophageal_adenocarcinoma_proxy": "Esophageal adenocarcinoma proxy",
    "upper_stomach_proxy": "Gastric cancer (study proxy for gastric cardia)",
    "kidney": "Kidney",
    "thyroid": "Thyroid",
    "multiple_myeloma": "Multiple myeloma",
    "meningioma": "Meningioma, including benign diagnoses",
    "endometrial": "Endometrial",
    "ovarian": "Ovarian",
    "postmenopausal_breast_age50_proxy": "Breast cancer in women aged 50 years or older",
}

TIED = "Multiple confirmed sites on the assigned date"

LATER = "Earliest confirmed site later than the assigned date"

TOTAL = "All primary composite events"

BREAST = "postmenopausal_breast_age50_proxy"


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def count_sites(sites, arm, landmark, end, old, confirmed, event, null_day):
    # The old-date composite decides who is a primary case. The later
    # confirmed-site date is used solely to audit and describe components.
    primary = (old != null_day) & (old > landmark) & (old <= end)
    check(
        np.array_equal(primary, event),
        "Patient-level event dates disagree with the publication frame",
    )
    pos = sites.pos.to_numpy()
    day = sites.day.to_numpy()
    derived = np.full(len(arm), null_day, dtype=np.int32)
    np.minimum.at(derived, pos, day)
    check(
        np.array_equal(derived, confirmed),
        "Earliest confirmed component dates do not reproduce the source composite",
    )
    check(
        np.array_equal(old != null_day, confirmed != null_day) and np.all(old <= confirmed),
        "Inconsistent dates for confirmed composite cases",
    )

    inside = (day > landmark[pos]) & (day <= end[pos])
    check(
        primary[pos[inside]].all(),
        "Confirmed component in follow-up without an original primary event",
    )
    same_day = inside & (day == old[pos])
    matches = np.bincount(pos[same_day], minlength=len(arm))
    unique = same_day & (matches[pos] == 1)
    tied = primary & (matches >= 2)
    later = primary & (matches == 0)
    check(
        np.array_equal(later, primary & (confirmed > old)),
        "Unexplained unmatched primary event date",
    )

    result = {}
    for treatment in (1, 0):
        persons = arm == treatment
        site_arm = persons[pos]
        any_counts = sites.loc[inside & site_arm, "site"].value_counts()
        unique_counts = sites.loc[unique & site_arm, "site"].value_counts()
        by_site = {s: (int(any_counts.get(s, 0)), int(unique_counts.get(s, 0))) for s in SITES}
        tied_n, later_n, total = (
            int(np.count_nonzero(x & persons)) for x in (tied, later, primary)
        )
        check(
            sum(n for _, n in by_site.values()) + tied_n + later_n == total,
            "The disjoint first-event categories do not sum to the arm total",
        )
        result[treatment] = {
            **by_site,
            TIED: (None, tied_n),
            LATER: (None, later_n),
            TOTAL: (None, total),
        }
    return result


NINE_SITES = (
    "colorectal",
    "pancreatic",
    "liver",
    "gallbladder",
    "esophageal_adenocarcinoma_proxy",
    "upper_stomach_proxy",
    "endometrial",
    "ovarian",
    "multiple_myeloma",
)
