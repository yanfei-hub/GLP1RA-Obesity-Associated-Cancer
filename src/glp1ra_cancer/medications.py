"""Subsequent medication records and observed BMI change from analysis 18."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import survival as v6
from .survival import NULL_DAY as NIL


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def aj(label, origin, obs, death, event):
    origin, obs, death, event = [
        np.asarray(x, dtype=np.int64) for x in (origin, obs, death, event)
    ]
    if not len(origin):
        return [dict(Analysis=label, N=0, Status="empty risk set")]
    require(
        (obs >= origin).all() and ((event == NIL) | (event >= origin)).all(),
        "Observation or event precedes the analysis origin.",
    )
    hit = (event != NIL) & (event <= obs) & (event <= death)
    died = ~hit & (death != NIL) & (death <= obs)
    time = np.where(hit, event, np.where(died, death, obs)) - origin
    require((time >= 0).all(), "Negative follow-up.")
    frame = pd.DataFrame(
        dict(
            Treatment=1,
            TimeDays=time,
            Weight=1.0,
            EventType=np.select([hit, died], [1, 2], default=0),
        )
    )
    estimates, _ = v6.weighted_cif_at_horizons(frame, (1, 3, 5))
    rows = []
    for x in estimates.itertuples():
        day = x.HorizonYears * 365.25
        at, ne = int((time >= day).sum()), int((hit & (time <= day)).sum())
        supported = at >= 11 and ne >= 11
        rows.append(
            dict(
                Analysis=label,
                N=len(time),
                Years=x.HorizonYears,
                AtRisk=at,
                EventsByHorizon=ne,
                CIF_pct=100 * x.AalenJohansenCIF if supported else None,
                Status="estimated" if supported else "limited support",
            )
        )
    return rows


def measured(x):
    x = pd.to_numeric(x, errors="raise")
    values = x.dropna()
    q = values.quantile([0.25, 0.5, 0.75]).tolist() if len(values) >= 11 else [None] * 3
    return dict(
        N=len(x),
        Measured=len(values),
        Measured_pct=100 * len(values) / len(x) if len(x) else None,
        Q1=q[0],
        Median=q[1],
        Q3=q[2],
    )
