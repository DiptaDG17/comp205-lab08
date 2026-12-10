# AGENTS.md

## Project
This repository refactors a monolithic accelerometer activity classification script (`messy_pipeline.py`) into a clean, modular, tested Python package (`activity`). The package loads raw sensor recordings, slices fixed-length windows, extracts time-domain features, evaluates classifiers using subject-grouped cross-validation with subject-level bootstrap confidence intervals, and exports fitted model parameters to JSON.

## Commands
- Run full test suite: `python -m pytest -q`
- Run targeted tests: `python -m pytest -q tests/test_pipeline.py -k <keyword>`
- Check repository status: `git status`
- Inspect changes: `git diff`
- Run training CLI: `python -m activity.train data/class_sensor_seed_SYNTHETIC.csv --step 50`

## Structure
- `activity/`: Core package modules (`data.py`, `windows.py`, `evaluate.py`, `export.py`, `train.py`).
- `tests/`: Automated test suite (`test_pipeline.py`, `test_repo.py`, `test_own.py`, and `fixtures/`).
- `docs/adr/`: Architecture Decision Records (`ADR-001.md`).
- `data/`: Local synthetic sensor datasets (never commit or include in agent prompts).

## Rules
- Implement one module per request and keep functions small, typed, and deterministic.
- Never modify `tests/test_pipeline.py`, `tests/test_repo.py`, or `tests/fixtures/`.
- Never read, reference, or transmit files inside `data/` or any personal data.
- Prevent preprocessing leakage and always split or bootstrap by `subject_id` rather than individual windows.
