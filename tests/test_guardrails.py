import pandas as pd

from commerceintent.guardrails import (
    GuardrailConfig,
    apply_guardrails_to_request,
)


def test_low_relevance_sponsored_item_is_deferred():
    frame = pd.DataFrame(
        [
            {
                "request_id": "r1",
                "product_id": "a",
                "brand_id": "b1",
                "is_sponsored": True,
                "relevance": 0.30,
                "final_score": 0.95,
            },
            {
                "request_id": "r1",
                "product_id": "b",
                "brand_id": "b2",
                "is_sponsored": False,
                "relevance": 0.90,
                "final_score": 0.80,
            },
        ]
    )

    ranked = apply_guardrails_to_request(
        frame,
        GuardrailConfig(
            minimum_relevance=0.60
        ),
    )

    assert ranked.iloc[0]["product_id"] == "b"
    assert (
        ranked.iloc[1]["guardrail_reason"]
        == "low_relevance_sponsored"
    )


def test_sponsored_density_is_limited():
    frame = pd.DataFrame(
        [
            {
                "request_id": "r1",
                "product_id": f"p{i}",
                "brand_id": f"b{i}",
                "is_sponsored": True,
                "relevance": 0.90,
                "final_score": 1.0 - i * 0.01,
            }
            for i in range(4)
        ]
    )

    ranked = apply_guardrails_to_request(
        frame,
        GuardrailConfig(
            max_sponsored_in_top_k=2,
            sponsored_window_k=5,
            max_same_brand_in_top_k=10,
        ),
    )

    top2 = ranked.head(2)

    assert top2["is_sponsored"].sum() == 2
    assert (
        ranked["guardrail_reason"]
        .eq("sponsored_density")
        .sum()
        >= 1
    )
