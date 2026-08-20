import numpy as np

from commerceintent.evaluation import (
    expected_calibration_error,
    ndcg_at_k,
    recall_at_k,
)


def test_perfect_ranking_has_ndcg_one():
    labels = np.array(
        [1.0, 1.0, 0.0, 0.0]
    )
    scores = np.array(
        [0.9, 0.8, 0.2, 0.1]
    )

    assert abs(
        ndcg_at_k(
            labels,
            scores,
            k=4,
        ) - 1.0
    ) < 1e-12


def test_recall_at_k():
    labels = np.array(
        [1.0, 0.0, 1.0, 0.0]
    )
    scores = np.array(
        [0.9, 0.8, 0.7, 0.1]
    )

    assert recall_at_k(
        labels,
        scores,
        k=2,
    ) == 0.5


def test_good_calibration_has_low_ece():
    y = np.array(
        [0, 0, 0, 1, 1, 1]
    )
    p = np.array(
        [0.05, 0.10, 0.15, 0.85, 0.90, 0.95]
    )

    assert expected_calibration_error(
        y,
        p,
        n_bins=5,
    ) < 0.2
