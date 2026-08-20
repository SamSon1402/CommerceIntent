from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RankingMetrics:
    ndcg_at_k: float
    recall_at_k: float
    expected_revenue_per_request: float
    catalog_coverage: float


def dcg(relevance: np.ndarray) -> float:
    if len(relevance) == 0:
        return 0.0

    discounts = np.log2(
        np.arange(2, len(relevance) + 2)
    )

    return float(
        np.sum(
            (2 ** relevance - 1)
            / discounts
        )
    )


def ndcg_at_k(
    labels: np.ndarray,
    scores: np.ndarray,
    k: int = 10,
) -> float:
    order = np.argsort(-scores)[:k]
    ranked_labels = labels[order]

    ideal = np.sort(labels)[::-1][:k]

    denominator = dcg(ideal)
    if denominator <= 0:
        return 0.0

    return dcg(ranked_labels) / denominator


def recall_at_k(
    labels: np.ndarray,
    scores: np.ndarray,
    k: int = 10,
) -> float:
    positives = float(np.sum(labels > 0))
    if positives == 0:
        return 0.0

    order = np.argsort(-scores)[:k]

    return float(
        np.sum(labels[order] > 0)
        / positives
    )


def expected_calibration_error(
    y_true: np.ndarray,
    probability: np.ndarray,
    n_bins: int = 10,
) -> float:
    y_true = np.asarray(y_true, dtype=float)
    probability = np.asarray(probability, dtype=float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for lower, upper in zip(
        bins[:-1],
        bins[1:],
    ):
        if upper == 1.0:
            mask = (
                (probability >= lower)
                & (probability <= upper)
            )
        else:
            mask = (
                (probability >= lower)
                & (probability < upper)
            )

        if not mask.any():
            continue

        confidence = probability[mask].mean()
        accuracy = y_true[mask].mean()

        ece += (
            mask.mean()
            * abs(confidence - accuracy)
        )

    return float(ece)


def evaluate_requests(
    df: pd.DataFrame,
    *,
    score_column: str,
    label_column: str,
    revenue_column: str,
    product_column: str = "product_id",
    k: int = 10,
) -> RankingMetrics:
    ndcgs = []
    recalls = []
    revenues = []

    for _, group in df.groupby(
        "request_id",
        sort=False,
    ):
        labels = group[label_column].to_numpy(
            dtype=float
        )
        scores = group[score_column].to_numpy(
            dtype=float
        )

        ndcgs.append(
            ndcg_at_k(
                labels,
                scores,
                k=k,
            )
        )

        recalls.append(
            recall_at_k(
                labels,
                scores,
                k=k,
            )
        )

        top = group.iloc[
            np.argsort(-scores)[:k]
        ]

        revenues.append(
            float(
                top[revenue_column].sum()
            )
        )

    unique_products_shown = df.loc[
        df.groupby("request_id")[score_column]
          .rank(method="first", ascending=False)
          <= k,
        product_column,
    ].nunique()

    catalog_size = df[product_column].nunique()

    return RankingMetrics(
        ndcg_at_k=float(np.mean(ndcgs)),
        recall_at_k=float(np.mean(recalls)),
        expected_revenue_per_request=float(
            np.mean(revenues)
        ),
        catalog_coverage=float(
            unique_products_shown
            / max(catalog_size, 1)
        ),
    )
