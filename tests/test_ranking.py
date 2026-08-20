import pandas as pd

from commerceintent.ranking import (
    RankingWeights,
    compute_final_score,
    rank_candidates,
)


def test_high_relevance_candidate_can_beat_higher_bid():
    frame = pd.DataFrame(
        {
            "request_id": ["r1", "r1"],
            "relevance": [0.95, 0.40],
            "p_click": [0.15, 0.16],
            "p_conversion": [0.10, 0.11],
            "advertiser_value": [0.2, 1.0],
            "experience_risk": [0.05, 0.40],
        }
    )

    ranked = rank_candidates(
        frame,
        RankingWeights(),
    )

    assert ranked.iloc[0]["relevance"] == 0.95


def test_score_column_is_created():
    frame = pd.DataFrame(
        {
            "relevance": [0.8],
            "p_click": [0.1],
            "p_conversion": [0.08],
            "advertiser_value": [0.4],
            "experience_risk": [0.1],
        }
    )

    score = compute_final_score(frame)

    assert len(score) == 1
    assert 0.0 <= score.iloc[0] <= 1.0
