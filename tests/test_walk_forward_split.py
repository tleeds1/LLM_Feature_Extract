from __future__ import annotations

import pytest

from src.models.walk_forward import (
    WalkForwardFold,
    generate_walk_forward_folds,
    quarter_sort_key,
)


def test_quarter_sort_key_parses_year_and_quarter():
    assert quarter_sort_key("2024Q1") == (2024, 1)
    assert quarter_sort_key("2019Q4") == (2019, 4)


@pytest.mark.parametrize("garbage", ["2024", "Q1", "2024-Q1", "2024Q5", "abcdQ1", ""])
def test_quarter_sort_key_raises_on_malformed_input(garbage):
    with pytest.raises(ValueError):
        quarter_sort_key(garbage)


def test_generate_walk_forward_folds_expanding_window():
    quarters = ["2023Q1", "2023Q2", "2023Q3", "2023Q4", "2024Q1", "2024Q2"]
    folds = generate_walk_forward_folds(quarters, min_train_quarters=4)

    assert len(folds) == 2
    assert folds[0] == WalkForwardFold(
        train_quarters=("2023Q1", "2023Q2", "2023Q3", "2023Q4"), test_quarter="2024Q1"
    )
    assert folds[1] == WalkForwardFold(
        train_quarters=("2023Q1", "2023Q2", "2023Q3", "2023Q4", "2024Q1"),
        test_quarter="2024Q2",
    )


def test_every_fold_train_quarters_strictly_precede_test_quarter():
    quarters = ["2022Q1", "2022Q2", "2022Q3", "2022Q4", "2023Q1", "2023Q2", "2023Q3"]
    folds = generate_walk_forward_folds(quarters, min_train_quarters=3)

    assert len(folds) > 0
    for fold in folds:
        test_key = quarter_sort_key(fold.test_quarter)
        for train_quarter in fold.train_quarters:
            assert quarter_sort_key(train_quarter) < test_key


def test_fewer_than_minimum_quarters_returns_empty_list():
    quarters = ["2024Q1", "2024Q2", "2024Q3"]
    assert generate_walk_forward_folds(quarters, min_train_quarters=4) == []


def test_generate_walk_forward_folds_dedupes_and_sorts_unordered_input():
    quarters = ["2024Q2", "2023Q4", "2024Q1", "2023Q4", "2023Q3"]
    folds = generate_walk_forward_folds(quarters, min_train_quarters=2)

    assert len(folds) == 2
    assert folds[0].train_quarters == ("2023Q3", "2023Q4")
    assert folds[0].test_quarter == "2024Q1"
    assert folds[1].train_quarters == ("2023Q3", "2023Q4", "2024Q1")
    assert folds[1].test_quarter == "2024Q2"
