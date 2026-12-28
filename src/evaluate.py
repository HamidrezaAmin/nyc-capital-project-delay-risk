"""Shared rules, so that every model in this project is tested in the same way."""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

HORIZON = 3    # the answer is known three snapshots later
TOP_N = 100    # length of the watch list at each snapshot


def load_known(path):
    """Read the Step 2 table and keep the rows with a known outcome."""
    table = pd.read_csv(path, dtype={"pid": str, "snapshot": str}, parse_dates=["data_date", "finish"])
    return table[table["slipped"].notna()].astype({"slipped": int}).reset_index(drop=True)


def rolling_splits(known, horizon=HORIZON):
    """Yield (test snapshot, training rows, test rows), moving forward in time.

    A row can be used for training only if its answer was already known
    at the test snapshot, so its own snapshot must be `horizon` or more earlier.
    """
    for test_t in sorted(known["t"].unique()):
        train = known[known["t"] <= test_t - horizon]
        test = known[known["t"] == test_t]
        if len(train) > 0:
            yield test_t, train, test


def hits_in_top(actual, predicted, n=TOP_N):
    """Number of real slips among the n highest predictions.

    Many rows can share one prediction. If such a group does not fit in the list
    completely, we count its average, so the row order cannot change the result.
    """
    rows = pd.DataFrame({"actual": list(actual), "predicted": list(predicted)})
    groups = rows.groupby("predicted")["actual"].agg(["size", "mean"]).sort_index(ascending=False)
    hits, places_left = 0.0, n
    for size, rate in groups.itertuples(index=False):
        taken = min(size, places_left)
        hits += taken * rate
        places_left -= taken
        if places_left == 0:
            break
    return hits


def auc_inside_agency(rows, column):
    """Average ranking quality inside each agency, weighted by the number of rows."""
    total, weight = 0.0, 0
    for _, group in rows.groupby("agency"):
        if group["slipped"].nunique() == 2:
            total += roc_auc_score(group["slipped"], group[column]) * len(group)
            weight += len(group)
    return total / weight


def score(results, column):
    """Score one column of predictions at each test snapshot."""
    lines = []
    for snapshot, rows in results.groupby("snapshot"):
        lines.append({
            "snapshot": snapshot,
            "brier": brier_score_loss(rows["slipped"], rows[column]),
            "auc": roc_auc_score(rows["slipped"], rows[column]),
            "auc_inside_agency": auc_inside_agency(rows, column),
            "hits_in_top": hits_in_top(rows["slipped"], rows[column]),
        })
    return pd.DataFrame(lines).set_index("snapshot")


def brier_gain(results, baseline, model, repeats=2000, seed=0):
    """How much lower is the model's Brier error than the baseline's?

    Returns the gain and its 95% interval. We resample whole projects, because
    the rows of one project in different snapshots are not independent.
    """
    rows = results[["pid", "snapshot"]].copy()
    rows["gain"] = (results[baseline] - results["slipped"]) ** 2 - (results[model] - results["slipped"]) ** 2
    grid = rows.pivot(index="pid", columns="snapshot", values="gain")   # one row per project
    present, values = grid.notna().to_numpy(float), grid.fillna(0).to_numpy()

    def average(weights):                      # average inside each snapshot, then over snapshots
        return ((weights @ values) / (weights @ present)).mean(axis=-1)

    draws = np.random.default_rng(seed).multinomial(len(grid), [1 / len(grid)] * len(grid), size=repeats)
    low, high = np.quantile(average(draws.astype(float)), [0.025, 0.975])
    return average(np.ones(len(grid))), low, high
