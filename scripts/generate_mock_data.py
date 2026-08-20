from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def sigmoid(
    x: np.ndarray,
) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def main(
    n_requests: int = 8000,
    candidates_per_request: int = 12,
    seed: int = 7,
) -> None:
    rng = np.random.default_rng(seed)

    rows = []

    brands = [
        "nordpeak",
        "alpineflow",
        "terrastide",
        "hikelite",
        "summitflex",
        "rockline",
    ]

    for request_index in range(
        n_requests
    ):
        request_id = (
            f"req_{request_index:07d}"
        )

        user_budget_sensitivity = rng.beta(
            2.5,
            2.0,
        )

        for candidate_index in range(
            candidates_per_request
        ):
            product_id = (
                f"sku_{rng.integers(0, 3000):05d}"
            )

            brand_id = str(
                rng.choice(brands)
            )

            relevance = rng.beta(
                4.0,
                2.0,
            )

            category_affinity = rng.beta(
                3.0,
                2.5,
            )

            brand_affinity = rng.beta(
                2.5,
                3.0,
            )

            price_norm = rng.beta(
                2.0,
                2.0,
            )

            is_sponsored = int(
                rng.random() < 0.35
            )

            bid_norm = (
                rng.beta(2.5, 2.0)
                if is_sponsored
                else 0.0
            )

            advertiser_value = (
                0.15
                + 0.85 * bid_norm
                if is_sponsored
                else 0.0
            )

            experience_risk = np.clip(
                0.65 * (1.0 - relevance)
                + 0.20 * is_sponsored
                + 0.15 * max(
                    price_norm
                    - user_budget_sensitivity,
                    0.0,
                ),
                0.0,
                1.0,
            )

            click_logit = (
                -3.3
                + 2.3 * relevance
                + 0.7 * category_affinity
                + 0.4 * brand_affinity
                - 0.4 * experience_risk
            )

            p_click = sigmoid(
                np.array([click_logit])
            )[0]

            clicked = int(
                rng.random() < p_click
            )

            conversion_logit = (
                -4.2
                + 1.4 * relevance
                + 1.0 * category_affinity
                + 0.5 * brand_affinity
                - 0.8 * price_norm
                + 0.5 * clicked
            )

            p_conversion = sigmoid(
                np.array(
                    [conversion_logit]
                )
            )[0]

            purchased = int(
                rng.random()
                < p_conversion
            )

            item_price = (
                35.0 + 145.0 * price_norm
            )

            expected_revenue = (
                p_conversion * item_price
            )

            rows.append(
                {
                    "request_id": request_id,
                    "session_id": (
                        f"s_{request_index:07d}"
                    ),
                    "user_id": (
                        f"u_{request_index:07d}"
                    ),
                    "product_id": product_id,
                    "brand_id": brand_id,
                    "is_sponsored": is_sponsored,
                    "relevance": relevance,
                    "category_affinity": category_affinity,
                    "brand_affinity": brand_affinity,
                    "price_norm": price_norm,
                    "bid_norm": bid_norm,
                    "advertiser_value": advertiser_value,
                    "experience_risk": experience_risk,
                    "clicked": clicked,
                    "purchased": purchased,
                    "expected_revenue": expected_revenue,
                }
            )

    frame = pd.DataFrame(rows)

    output = Path(
        "data/interactions.parquet"
    )
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame.to_parquet(
        output,
        index=False,
    )

    candidates = frame.drop(
        columns=[
            "clicked",
            "purchased",
        ]
    )

    candidates.to_parquet(
        "data/candidates.parquet",
        index=False,
    )

    print(
        f"Wrote {len(frame):,} interactions"
    )
    print(
        f"CTR: {frame.clicked.mean():.3%}"
    )
    print(
        f"CVR: {frame.purchased.mean():.3%}"
    )


if __name__ == "__main__":
    main()
