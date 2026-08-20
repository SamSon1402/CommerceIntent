from __future__ import annotations

from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True)
class GuardrailConfig:
    minimum_relevance: float = 0.60
    sponsored_window_k: int = 5
    max_sponsored_in_top_k: int = 2
    max_same_brand_in_top_k: int = 2


def apply_guardrails_to_request(
    ranked: pd.DataFrame,
    config: GuardrailConfig = GuardrailConfig(),
) -> pd.DataFrame:
    """
    Greedy slate construction.

    The function demonstrates policy constraints after model scoring:
      - sponsored items must meet a relevance floor
      - sponsorship density is limited in the first K positions
      - duplicate-brand concentration is limited

    A production system would likely solve a constrained optimization problem
    with auction/budget rules included.
    """
    ranked = ranked.sort_values(
        "final_score",
        ascending=False,
    )

    selected_rows = []
    deferred_rows = []

    sponsored_in_window = 0
    brand_counts: dict[str, int] = {}

    for row in ranked.itertuples(index=False):
        reason = None

        if (
            bool(row.is_sponsored)
            and row.relevance < config.minimum_relevance
        ):
            reason = "low_relevance_sponsored"

        current_position = len(selected_rows) + 1

        if (
            reason is None
            and bool(row.is_sponsored)
            and current_position <= config.sponsored_window_k
            and sponsored_in_window >= config.max_sponsored_in_top_k
        ):
            reason = "sponsored_density"

        brand_count = brand_counts.get(str(row.brand_id), 0)
        if (
            reason is None
            and brand_count >= config.max_same_brand_in_top_k
        ):
            reason = "brand_concentration"

        record = row._asdict()

        if reason is None:
            selected_rows.append(record)
            brand_counts[str(row.brand_id)] = brand_count + 1

            if (
                bool(row.is_sponsored)
                and current_position <= config.sponsored_window_k
            ):
                sponsored_in_window += 1
        else:
            record["guardrail_reason"] = reason
            deferred_rows.append(record)

    output = pd.DataFrame(
        selected_rows + deferred_rows
    )

    if "guardrail_reason" not in output:
        output["guardrail_reason"] = None

    output["final_rank"] = range(1, len(output) + 1)

    return output


def apply_guardrails(
    ranked: pd.DataFrame,
    config: GuardrailConfig = GuardrailConfig(),
) -> pd.DataFrame:
    frames = []

    for _, group in ranked.groupby(
        "request_id",
        sort=False,
    ):
        frames.append(
            apply_guardrails_to_request(
                group,
                config,
            )
        )

    return pd.concat(
        frames,
        ignore_index=True,
    )
