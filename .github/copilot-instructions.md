## Copilot instructions for this repository

This file gives focused, actionable guidance to AI coding assistants working in this repo. Keep entries short and concrete; reference the exact files below when relevant.

- Project root: this is a small prototype that runs end-to-end from notebooks and has a minimal API in `api/main.py`.
- Quick setup (use `run_pipeline.sh` for a reproducible start):
  - Create venv and install: `./run_pipeline.sh` (this creates `venv`, installs requirements, and generates `data/synthetic_transactions.csv`).
  - If working manually: `python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt`.

- Primary workflow locations:
  - Data generator: `src/generate_data.py` (creates `data/synthetic_transactions.csv`).
  - Notebook pipeline: `notebooks/anomaly_detection.ipynb` — canonical end-to-end execution (preprocess -> train -> score -> explain -> save outputs).
  - Output files: `outputs/flagged_misc_transactions.csv` and `outputs/detailed_signals.csv` (written by the notebook).
  - API server: `api/main.py` (FastAPI thin wrapper over scoring; run with `uvicorn api.main:app`).

- Key modules & where to look for behavior:
  - `src/preprocessing.py` — feature engineering decisions (temporal features, amount transforms, `feature_columns`, and rarity flags). Use this file to understand data shapes and feature names.
  - `src/models.py` — implements `AnomalyDetector` (IsolationForest + Autoencoder + Z-score). Note: models use a global random seed (42) and the autoencoder trains for 50 epochs.
  - `src/scoring.py` — `RiskScorer` contains model weightings and the seven rule-based signals (names: `rule_manual_misc`, `rule_rare_cost_center_high_amount`, `rule_vague_description`, `rule_near_threshold`, `rule_one_off`, `rule_manual_missing_cc`, `rule_high_amount_user_journal`). Rule weights are applied and `rule_based_score` is clipped to [0,1].
  - `src/explainability.py` — human-readable explanation templates matching the rule names above. Use this to surface explanations; the function `generate_explanation` composes the final message.

- Important constants & conventions to follow in edits:
  - Deterministic seed: `42` is used across generator, preprocessor, and models. Preserve or explicitly change this in all modules when changing randomness.
  - Feature set canonicalization: `TransactionPreprocessor.feature_columns` is the canonical ordered list of model inputs; updates must keep ordering and types in mind (float32 array returned by `fit_transform`).
  - Output scale: model scores are normalized 0–1 and final `risk_score` is scaled to 0–100 by `RiskScorer.calculate_final_risk_scores`.

- Common developer tasks & quick checks:
  - If imports fail: ensure you are at project root and `venv` is activated; notebooks add `src` to sys.path via `sys.path.insert(0, str(Path.cwd().parent / 'src'))`.
  - If `data/synthetic_transactions.csv` missing: run `python3 src/generate_data.py` or use `./run_pipeline.sh`.
  - To reproduce notebook run non-interactively: `jupyter nbconvert --to notebook --execute notebooks/anomaly_detection.ipynb --output executed.ipynb`.

- Patterns and gotchas for the assistant to respect when editing code:
  - Keep numeric weightings and thresholds explicit in `src/scoring.py` and `src/preprocessing.py`; changing them affects outputs and reproducibility.
  - The preprocessor `transform` currently calls `fit_transform` for simplicity (it re-fits on new data). If you change this to use stored frequencies, update both `fit_transform` and `transform` and ensure backward compatibility.
  - Autoencoder training is lightweight (50 epochs, small network). If you increase model complexity, add GPU checks and keep training deterministic (seed + torch.manual_seed).
  - When adding new features, update `feature_columns` in `preprocessing.py`, update `src/models.py` to accept new input_dim`, and update any notebook cells that enumerate `preprocessor.feature_columns`.

- Files to reference for examples in PR descriptions or tests:
  - Use `notebooks/anomaly_detection.ipynb` as the canonical demo for end-to-end behavior and example outputs.
  - Use `src/generate_data.py` to create deterministic test inputs for unit tests (RANDOM_SEED = 42).

- Minimal PR acceptance checklist for small changes (to help triage):
  1. Run `./run_pipeline.sh` or the notebook to confirm end-to-end runs and outputs are generated.
 2. Verify `preprocessor.feature_columns` remains accurate for model input shapes.
 3. If changing rules or weights, include a short note with before/after example of `outputs/detailed_signals.csv` for 10 sample rows.
 4. Keep explanations in `src/explainability.py` aligned with rule names in `src/scoring.py`.

If anything in these instructions is unclear or you want additional examples (unit tests, CI hints, or API contract details), tell me which area to expand and I will iterate.
