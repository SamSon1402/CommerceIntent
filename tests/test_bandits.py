import numpy as np

from commerceintent.bandits import (
    BetaArm,
    choose_arm,
)


def test_beta_arm_updates():
    arm = BetaArm()

    arm.update(1)
    arm.update(0)

    assert arm.alpha == 2.0
    assert arm.beta == 2.0


def test_choose_arm_returns_valid_index():
    rng = np.random.default_rng(7)

    arms = [
        BetaArm(10, 2),
        BetaArm(2, 10),
    ]

    selected = choose_arm(
        arms,
        rng=rng,
    )

    assert selected in (0, 1)
