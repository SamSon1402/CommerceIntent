from __future__ import annotations

from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from commerceintent.evaluation import (
    evaluate_requests,
    expected_calibration_error,
)
from commerceintent.io import (
    read_frame,
    require_columns,
)
from commerceintent.models import BinaryOutcomeModel
from commerceintent.pipeline import RankerPipeline


app = typer.Typer(
    add_completion=False,
    help="CommerceIntent sponsored-product ranking workflow.",
)

console = Console()


def parse_columns(
    value: str,
) -> list[str]:
    return [
        item.strip()
        for item in value.split(",")
        if item.strip()
    ]


@app.command()
def train(
    input: Annotated[str, typer.Option("--input")],
    features: Annotated[str, typer.Option("--features")],
    output_dir: Annotated[str, typer.Option("--output-dir")] = "artifacts",
) -> None:
    df = read_frame(input)
    feature_columns = parse_columns(features)

    require_columns(
        df,
        [
            *feature_columns,
            "clicked",
            "purchased",
        ],
    )

    ctr = BinaryOutcomeModel.default(
        feature_columns
    )
    cvr = BinaryOutcomeModel.default(
        feature_columns
    )

    ctr_metrics = ctr.fit(
        df,
        "clicked",
    )
    cvr_metrics = cvr.fit(
        df,
        "purchased",
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    ctr.save(
        output_dir / "ctr.joblib"
    )
    cvr.save(
        output_dir / "cvr.joblib"
    )

    console.print(
        "[bold]Training complete[/bold]\n"
        f"CTR validation log loss: "
        f"{ctr_metrics['validation_log_loss']:.4f}\n"
        f"CVR validation log loss: "
        f"{cvr_metrics['validation_log_loss']:.4f}"
    )


@app.command()
def rank(
    candidates: Annotated[str, typer.Option("--candidates")],
    models: Annotated[str, typer.Option("--models")] = "artifacts",
    output: Annotated[str, typer.Option("--output")] = "data/ranked.parquet",
) -> None:
    frame = read_frame(candidates)

    pipeline = RankerPipeline.load(
        models
    )

    ranked = pipeline.score(
        frame
    )

    Path(output).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    ranked.to_parquet(
        output,
        index=False,
    )

    console.print(
        f"Wrote {len(ranked):,} ranked rows to {output}"
    )


@app.command()
def evaluate(
    input: Annotated[str, typer.Option("--input")],
    score_column: Annotated[str, typer.Option("--score-column")] = "final_score",
    label_column: Annotated[str, typer.Option("--label-column")] = "purchased",
    revenue_column: Annotated[str, typer.Option("--revenue-column")] = "expected_revenue",
) -> None:
    df = read_frame(input)

    require_columns(
        df,
        [
            "request_id",
            score_column,
            label_column,
            revenue_column,
            "product_id",
        ],
    )

    metrics = evaluate_requests(
        df,
        score_column=score_column,
        label_column=label_column,
        revenue_column=revenue_column,
    )

    table = Table(
        title="Offline ranking evaluation"
    )
    table.add_column("metric")
    table.add_column("value", justify="right")

    table.add_row(
        "NDCG@10",
        f"{metrics.ndcg_at_k:.4f}",
    )
    table.add_row(
        "Recall@10",
        f"{metrics.recall_at_k:.4f}",
    )
    table.add_row(
        "Expected revenue / request",
        f"€{metrics.expected_revenue_per_request:.4f}",
    )
    table.add_row(
        "Catalog coverage",
        f"{metrics.catalog_coverage:.2%}",
    )

    console.print(table)

    if "p_conversion" in df.columns:
        ece = expected_calibration_error(
            df[label_column].to_numpy(),
            df["p_conversion"].to_numpy(),
        )

        console.print(
            f"CVR calibration ECE: {ece:.4f}"
        )


if __name__ == "__main__":
    app()
