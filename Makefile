PY ?= python
export PYTHONPATH := src

.PHONY: install data run quick test serve simulate world world-quick ieee

install:
	pip install -r requirements.txt

# Downloads need a Kaggle account that accepted the competition rules.
data:
	@echo "Place train_transaction.csv and train_identity.csv in data/raw/ (kaggle.com/c/ieee-fraud-detection/data)"

run:  ## full pipeline -> results/ and models/
	$(PY) -m fraudlab.pipeline --raw data/raw --out results

quick:  ## 20% of rows, for a fast smoke test
	$(PY) -m fraudlab.pipeline --raw data/raw --out results_quick --quick

simulate:
	$(PY) -c "from fraudlab import simulator; print(simulator.run_rounds().round(3).to_string(index=False))"

test:
	$(PY) -m pytest -q

serve:
	$(PY) -m uvicorn fraudlab.api:app --port 8000

world:  ## SYNTHETIC rewards-farming world -> results/world/ and models/world/ (~30 s)
	$(PY) -m fraudlab.world.pipeline

world-quick:
	$(PY) -m fraudlab.world.pipeline --quick --out results_quick/world --models models_quick/world

ieee:  ## real-data pipeline v2 (IEEE-CIS): delayed labels, graph, backtest, SHAP -> results/ieee/
	$(PY) -m fraudlab.ieee.pipeline
