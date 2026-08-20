from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pandas as pd

from commerceintent.guardrails import (
    GuardrailConfig,
    apply_guardrails,
)
from commerceintent.models import BinaryOutcomeModel
from commerceintent.ranking import (
    RankingWeights,
    rank_candidates,
)


@dataclass
class RankerPipeline:
    ctr_model: BinaryOutcomeModel
    cvr_model: BinaryOutcomeModel
    weights: RankingWeights = RankingWeights()
    guardrails: GuardrailConfig = GuardrailConfig()

    def score(
        self,
        candidates: pd.DataFrame,
    ) -> pd.DataFrame:
        frame = candidates.copy()

        frame["p_click"] = (
            self.ctr_model.predict_proba(frame)
        )

        frame["p_conversion"] = (
            self.cvr_model.predict_proba(frame)
        )

        ranked = rank_candidates(
            frame,
            self.weights,
        )

        return apply_guardrails(
            ranked,
            self.guardrails,
        )

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
    ) -> "RankerPipeline":
        model_dir = Path(model_dir)

        return cls(
            ctr_model=BinaryOutcomeModel.load(
                model_dir / "ctr.joblib"
            ),
            cvr_model=BinaryOutcomeModel.load(
                model_dir / "cvr.joblib"
            ),
        )
