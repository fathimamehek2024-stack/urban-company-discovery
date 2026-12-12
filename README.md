# Urban Company — AI Discovery Engine (90-Day Repeat Booking Analysis)

Python project for ingesting, cleaning, extracting, evaluating, and sizing customer feedback opportunities around Urban Company home services.

## Setup

1. Copy `.env.example` to `.env` and add your LLM API keys (never commit `.env`):
   ```bash
   cp .env.example .env
   ```
2. Install dependencies using `uv`:
   ```bash
   uv sync
   ```
3. Run the Streamlit dashboard:
   ```bash
   uv run streamlit run app/dashboard.py
   ```

## Project Structure

- `config.py` — Single source of truth for `CATEGORIES`, `SOURCES`, `DATASET_VERSION`, `MAX_RECORDS_PER_SOURCE`, `RANDOM_SEED`, and directory paths.
- `schemas.py` — Dataclasses, pandas dtype definitions, and `empty_table()` helpers for `raw_records`, `clean_records`, `extractions`, `golden`, `evals`, and `opportunities`.
- `coverage_log.json` — Log for source access limits (e.g., HTTP 403s).
- `cache/` — Deterministic cache for LLM call results keyed by `record_id + prompt_version`.
- `data/` — Stage directories (`raw`, `clean`, `golden`, `extractions`, `evals`, `opportunities`).
- `app/` — Streamlit dashboard (`app/dashboard.py`).
