"""Official actual-by-prediction cost matrix and simulated capacity rules."""

import numpy as np

COST = np.array(
    [
        [0, 7, 8, 9, 10],
        [200, 0, 7, 8, 9],
        [300, 200, 0, 7, 8],
        [400, 300, 200, 0, 7],
        [500, 400, 300, 200, 0],
    ]
)
P = ["p" + str(i) for i in range(5)]
GAIN = COST[:, 0] - COST[:, 4]


def labels(delta, event):
    d = np.round(np.asarray(delta), 6)
    known = (d >= 0) & ((np.asarray(event) == 1) | (d >= 48))
    return np.where(known, 4 - np.searchsorted([6, 12, 24, 48], d, side="right"), -1)


def select(df, method, k):
    if k < 0 or df.vehicle_id.duplicated().any():
        raise ValueError("Invalid capacity or duplicate vehicles")
    if method == "risk":
        score = df.p3 + df.p4
    elif method == "cost":
        score = df[P] @ GAIN
    else:
        score = df[method]
    order = df.assign(score=score).sort_values(
        ["score", "vehicle_id"], ascending=[False, True]
    )
    if method == "cost":
        order = order[order.score > 0]
    return order.head(k)
