from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split


@dataclass
class BinaryOutcomeModel:
    feature_columns: list[str]
    model: HistGradientBoostingClassifier

    @classmethod
    def default(
        cls,
        feature_columns: list[str],
        random_state: int = 42,
    ) -> "BinaryOutcomeModel":
        model = HistGradientBoostingClassifier(
            learning_rate=0.06,
            max_depth=6,
            max_iter=180,
            l2_regularization=0.1,
            random_state=random_state,
        )
        return cls(
            feature_columns=feature_columns,
            model=model,
        )

    def fit(
        self,
        df: pd.DataFrame,
        label_column: str,
    ) -> dict[str, float]:
        train, valid = train_test_split(
            df,
            test_size=0.2,
            random_state=42,
            stratify=df[label_column],
        )

        self.model.fit(
            train[self.feature_columns],
            train[label_column],
        )

        valid_probability = self.predict_proba(valid)

        return {
            "validation_log_loss": float(
                log_loss(
                    valid[label_column],
                    valid_probability,
                )
            ),
            "validation_positive_rate": float(
                valid[label_column].mean()
            ),
        }

    def predict_proba(
        self,
        df: pd.DataFrame,
    ) -> np.ndarray:
        return self.model.predict_proba(
            df[self.feature_columns]
        )[:, 1]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "feature_columns": self.feature_columns,
                "model": self.model,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "BinaryOutcomeModel":
        payload = joblib.load(path)
        return cls(
            feature_columns=payload["feature_columns"],
            model=payload["model"],
        )
