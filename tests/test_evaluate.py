"""Tests for the rules that every result in this project depends on. Run with: pytest"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from evaluate import HORIZON, brier_gain, hits_in_top, rolling_splits


@pytest.fixture
def rows():
    """40 invented projects, each seen in 8 snapshots."""
    rng = np.random.default_rng(1)
    table = pd.DataFrame([(str(p), t, f"s{t}") for p in range(40) for t in range(8)],
                         columns=["pid", "t", "snapshot"])
    table["slipped"] = rng.integers(0, 2, len(table))
    return table


def test_training_answers_are_already_known(rows):
    splits = list(rolling_splits(rows))
    assert [t for t, _, _ in splits] == [3, 4, 5, 6, 7]
    for t, train, test in splits:
        assert (train["t"] + HORIZON <= t).all()
        assert (test["t"] == t).all()


def test_ties_do_not_depend_on_row_order():
    assert hits_in_top([1, 0, 1, 1, 0], [0.9, 0.6, 0.6, 0.2, 0.1], n=2) == 1.5
    assert hits_in_top([1, 1, 0, 1, 0], [0.9, 0.6, 0.6, 0.2, 0.1], n=2) == 1.5


def test_equal_models_have_no_gain(rows):
    rows["a"] = rows["b"] = 0.5
    assert brier_gain(rows, "a", "b", repeats=50) == (0, 0, 0)


def test_better_model_has_positive_gain(rows):
    rows["guess"] = 0.5
    rows["perfect"] = rows["slipped"].astype(float)
    gain, low, high = brier_gain(rows, "guess", "perfect", repeats=50)
    assert gain == pytest.approx(0.25)
    assert low > 0
