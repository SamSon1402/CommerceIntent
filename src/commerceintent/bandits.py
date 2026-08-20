from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class BetaArm:
    """
    Beta-Bernoulli Thompson Sampling arm.

    Useful for controlled exploration between ranking policies when the reward
    is binary (for example click or conversion). This is intentionally simple;
    a production contextual bandit would condition on request features.
    """
    alpha: float = 1.0
    beta: float = 1.0

    def sample(
        self,
        rng: np.random.Generator,
    ) -> float:
        return float(
            rng.beta(
                self.alpha,
                self.beta,
            )
        )

    def update(
        self,
        reward: int,
    ) -> None:
        if reward not in (0, 1):
            raise ValueError(
                "BetaArm reward must be 0 or 1"
            )

        self.alpha += reward
        self.beta += 1 - reward


def choose_arm(
    arms: list[BetaArm],
    *,
    rng: np.random.Generator,
) -> int:
    draws = [
        arm.sample(rng)
        for arm in arms
    ]

    return int(
        np.argmax(draws)
    )
