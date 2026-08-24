# Phase 5/6/7 each consume a run_id produced by the previous phase (see runs/).
# `make all` cannot chain them automatically since that run_id isn't known
# ahead of time; run them individually and pass RUN=<run_id> as shown below.
.PHONY: install test lint phase1 phase2 phase3 phase4 phase5 phase6 phase7

install:
	pip install -r requirements.txt

test:
	pytest -q

lint:
	ruff check src tests scripts
	black --check src tests scripts

phase1:
	python scripts/run_phase1_data_collection.py

phase2:
	python scripts/run_phase2_transcripts.py

phase3:
	python scripts/run_phase3_price_features.py

phase4:
	python scripts/run_phase4_llm_features.py --yes

phase5:
	python scripts/run_phase5_train_models.py

# make phase6 RUN=phase5_20260823T142233Z
phase6:
	python scripts/run_phase6_evaluate.py --phase5-run-id $(RUN)

# make phase7 RUN=phase6_20260823T143011Z
phase7:
	python scripts/run_phase7_report.py --phase6-run-id $(RUN)
