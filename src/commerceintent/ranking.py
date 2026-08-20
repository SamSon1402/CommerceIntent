from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RankingWeights:
    relevance: float = 0.35
    p_click: float = 0.20
    p_conversion: float = 0.20
    advertiser_value: float = 0.15
    experience_risk: float = -0.10


def minmax_scale(
    values: pd.Series,
    eps: float = 1e-9,
) -> pd.Series:
    minimum = float(values.min())
    maximum = float(values.max())

    if maximum - minimum < eps:
        return pd.Series(
            np.zeros(len(values)),
            index=values.index,
        )

    return (values - minimum) / (maximum - minimum)


def compute_final_score(
    candidates: pd.DataFrame,
    weights: RankingWeights = RankingWeights(),
) -> pd.Series:
    """
    Multi-objective ranking score.

    Inputs are assumed to be normalized to [0,1], except advertiser_value,
    which is normalized within request before scoring.
    """
    advertiser_value = minmax_scale(
        candidates["advertiser_value"]
    )

    score = (
        weights.relevance * candidates["relevance"]
        + weights.p_click * candidates["p_click"]
        + weights.p_conversion * candidates["p_conversion"]
        + weights.advertiser_value * advertiser_value
        + weights.experience_risk * candidates["experience_risk"]
    )

    return score.rename("final_score")


def rank_candidates(
    candidates: pd.DataFrame,
    weights: RankingWeights = RankingWeights(),
) -> pd.DataFrame:
    scored = candidates.copy()
    scored["final_score"] = compute_final_score(
        scored,
        weights,
    )

    return (
        scored
        .sort_values(
            ["request_id", "final_score"],
            ascending=[True, False],
        )
        .assign(
            raw_rank=lambda frame:
                frame.groupby("request_id").cumcount() + 1
        )
    )
