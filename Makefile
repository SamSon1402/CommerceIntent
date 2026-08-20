.PHONY: install mock test train rank

install:
	python -m pip install -e ".[dev]"

mock:
	python scripts/generate_mock_data.py

test:
	pytest -q

train:
	commerceintent train \
	  --input data/interactions.parquet \
	  --features relevance,category_affinity,brand_affinity,price_norm,bid_norm,advertiser_value,experience_risk

rank:
	commerceintent rank \
	  --candidates data/candidates.parquet \
	  --models artifacts \
	  --output data/ranked.parquet
