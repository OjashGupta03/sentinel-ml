# SentinelML

SentinelML is a production-oriented learning project for real-time fraud
detection. V0 aims to produce a reproducible baseline ML model. The current
focus is Sparkov ingestion and validation. Leave training for a separate task.

Later work includes experiment tracking, data versioning, orchestration, CI/CD,
cloud deployment, feature stores, monitoring, drift detection, retraining and
model promotion. Keep the current milestone local and simple.

## Engineering rules

- Use Python 3.12 and uv. Keep dependencies in pyproject.toml and the resolution
  in uv.lock. Ask before installing dependencies or infrastructure tools.
- Put reusable logic in src/sentinel_ml/ and pytest tests in tests/. Prefer
  small typed functions with explicit inputs and outputs. Keep file access,
  validation and reporting separate so tests can exercise each independently.
- Accept pathlib.Path inputs. Avoid machine-specific paths and import-time I/O.
- Explain important choices, trade-offs and verification steps. Document
  assumptions that affect reproducibility, including data splits and seeds.
- Check Git status before editing. Preserve unrelated and untracked work.
  Never commit or push without explicit approval.

## Data handling

- Treat data/raw/fraudTrain.csv and data/raw/fraudTest.csv as read-only.
  Never commit raw data. Keep generated outputs in ignored directories.
- Preserve the supplied split. Reserve test data for evaluation and fit any
  learned transformations on training data alone. Keep is_fraud out of features.
- Preserve identifiers and postal codes as strings. Validate the schema before
  using it. Report failures with field names and counts, without row contents.
- Prefer headers and aggregate statistics. Avoid printing or copying customer
  records, even for synthetic data. Use invented fixtures for tests.

## Local checks

From the repository root with the existing uv environment, run

- `uv run --no-sync ruff check .`
- `uv run --no-sync ruff format --check .`
- `uv run --no-sync pytest` once tests exist

For aggregate training data profiling, run
`uv run --no-sync python -m sentinel_ml.data_profile` from the root with
the local dataset present. The profiler reads the full training CSV into memory.
