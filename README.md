# CommerceIntent

A portfolio-grade sponsored-product ranking project for commerce media / Product Data Science.

This repository demonstrates how I would structure a ranking system that balances:

- shopper relevance
- predicted click probability
- predicted conversion probability
- advertiser value
- product diversity
- ad-experience guardrails

The analytical core is implemented in Python and SQL. The repository is intentionally about **60% of a real production system**: enough to show ranking architecture, model evaluation, experimentation thinking, and product decision logic without pretending to implement a complete low-latency ad-serving platform.

## Architecture

```text
query + context
      |
      v
candidate generation
      |
      v
feature join (SQL)
      |
      +--> semantic relevance
      +--> p(click)
      +--> p(conversion)
      +--> advertiser value
      +--> experience risk
      |
      v
multi-objective score
      |
      v
guardrails
  - max sponsored density
  - relevance threshold
  - duplicate brand control
      |
      v
ranked slate
      |
      +--> offline evaluation
      |      - NDCG@K
      |      - Recall@K
      |      - calibration
      |      - catalog coverage
      |
      +--> online experiment
             - treatment assignment
             - CTR/CVR/revenue guardrails
```

## Main product question

> Which products should we show, and in what order, so that we improve shopper relevance and conversion while still creating advertiser value?

A simplified score is:

```text
score =
    0.35 * relevance
  + 0.20 * p_click
  + 0.20 * p_conversion
  + 0.15 * advertiser_value
  - 0.10 * experience_risk
```

The final ranking is not pure score sorting. Policy constraints can demote or remove items that violate experience requirements.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

python scripts/generate_mock_data.py

commerceintent train \
  --input data/interactions.parquet \
  --features relevance,price_norm,bid_norm,brand_affinity,category_affinity

commerceintent rank \
  --candidates data/candidates.parquet \
  --models artifacts \
  --top-k 10

commerceintent evaluate \
  --input data/evaluation.parquet \
  --score-column final_score \
  --label-column purchased
```

## What is implemented

- SQL feature extraction
- candidate feature schema
- CTR/CVR model wrappers
- calibration helper
- multi-objective ranking score
- sponsored-density guardrail
- minimum relevance guardrail
- duplicate-brand control
- NDCG@K / Recall@K
- expected revenue per session
- catalog coverage
- calibration error
- experiment metric comparison
- Thompson Sampling helper for exploration
- CLI and unit tests
- synthetic commerce-media data generator

## What is intentionally not implemented

A production version would additionally require:

- ANN/vector search service for retrieval
- distributed feature store
- real-time event ingestion
- GPU/CPU model-serving layer
- millisecond latency budget enforcement
- online feature freshness guarantees
- bid pacing / auction integration
- advertiser budget constraints
- model registry
- shadow/canary deployment system
- distributed experiment service
- monitoring/alerting
- privacy/access-control enforcement

Those pieces are deliberately omitted so the core ranking logic is easy to inspect in an interview.

All included datasets are synthetic.
