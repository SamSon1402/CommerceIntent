from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import norm


@dataclass(frozen=True)
class ExperimentLift:
    metric: str
    control_mean: float
    treatment_mean: float
    relative_lift: float
    ci_low: float
    ci_high: float


def compare_metric(
    df: pd.DataFrame,
    *,
    treatment_column: str,
    metric_column: str,
    alpha: float = 0.05,
) -> ExperimentLift:
    """
    Simple difference-in-means experiment summary.

    For heavy-tailed revenue metrics, production code would typically use
    robust variance estimation, bootstrap, CUPED, or winsorization policies.
    """
    control = df.loc[
        df[treatment_column] == 0,
        metric_column,
    ].astype(float)

    treatment = df.loc[
        df[treatment_column] == 1,
        metric_column,
    ].astype(float)

    c_mean = float(control.mean())
    t_mean = float(treatment.mean())

    diff = t_mean - c_mean

    se = np.sqrt(
        treatment.var(ddof=1) / len(treatment)
        + control.var(ddof=1) / len(control)
    )

    z = float(
        norm.ppf(
            1 - alpha / 2
        )
    )

    relative_lift = (
        diff / c_mean
        if abs(c_mean) > 1e-12
        else np.nan
    )

    return ExperimentLift(
        metric=metric_column,
        control_mean=c_mean,
        treatment_mean=t_mean,
        relative_lift=float(relative_lift),
        ci_low=float(diff - z * se),
        ci_high=float(diff + z * se),
    )
