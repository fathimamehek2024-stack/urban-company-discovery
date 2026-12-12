"""Schema stubs (dataclasses and pandas dtypes) for the discovery engine tables."""

from dataclasses import dataclass
from typing import Optional
import pandas as pd


@dataclass
class RawRecord:
    """Raw feedback record ingested from a public source."""

    id: str
    source: str
    date: str
    language: str
    url: str
    text: str
    dataset_version: str


@dataclass
class CleanRecord:
    """Cleaning and exclusion status for a raw record."""

    id: str
    excluded: bool
    exclusion_reason: Optional[str] = None


@dataclass
class Extraction:
    """Structured LLM extraction output for a record."""

    id: str
    schema_json: str
    prompt_version: str
    model: str
    quote_verified: bool


@dataclass
class GoldenRecord:
    """Human-annotated ground-truth record for evaluation."""

    id: str
    human_labels_json: str
    split: str


@dataclass
class EvalRecord:
    """Evaluation agreement metric for a specific extracted field."""

    run_id: str
    field: str
    n: int
    agree: float
    notes: Optional[str] = None


@dataclass
class Opportunity:
    """Aggregated opportunity sizing and 90-day repeat-booking lift estimate."""

    theme: str
    node: str
    n: int
    frequency: float
    lift: float
    lift_lo: float
    lift_hi: float
    severity: float
    stated_share: float
    fit: float
    fit_reason: str


RAW_RECORDS_DTYPES: dict[str, str] = {
    "id": "string",
    "source": "string",
    "date": "string",
    "language": "string",
    "url": "string",
    "text": "string",
    "dataset_version": "string",
}

CLEAN_RECORDS_DTYPES: dict[str, str] = {
    "id": "string",
    "excluded": "boolean",
    "exclusion_reason": "string",
}

EXTRACTIONS_DTYPES: dict[str, str] = {
    "id": "string",
    "schema_json": "string",
    "prompt_version": "string",
    "model": "string",
    "quote_verified": "boolean",
}

GOLDEN_DTYPES: dict[str, str] = {
    "id": "string",
    "human_labels_json": "string",
    "split": "string",
}

EVALS_DTYPES: dict[str, str] = {
    "run_id": "string",
    "field": "string",
    "n": "Int64",
    "agree": "Float64",
    "notes": "string",
}

OPPORTUNITIES_DTYPES: dict[str, str] = {
    "theme": "string",
    "node": "string",
    "n": "Int64",
    "frequency": "Float64",
    "lift": "Float64",
    "lift_lo": "Float64",
    "lift_hi": "Float64",
    "severity": "Float64",
    "stated_share": "Float64",
    "fit": "Float64",
    "fit_reason": "string",
}

TABLE_SCHEMAS: dict[str, dict[str, str]] = {
    "raw_records": RAW_RECORDS_DTYPES,
    "clean_records": CLEAN_RECORDS_DTYPES,
    "extractions": EXTRACTIONS_DTYPES,
    "golden": GOLDEN_DTYPES,
    "evals": EVALS_DTYPES,
    "opportunities": OPPORTUNITIES_DTYPES,
}


def empty_table(table_name: str) -> pd.DataFrame:
    """Return an empty DataFrame with the canonical columns and dtypes for table_name."""
    if table_name not in TABLE_SCHEMAS:
        raise ValueError(f"Unknown table '{table_name}'. Expected one of {list(TABLE_SCHEMAS)}")
    dtypes = TABLE_SCHEMAS[table_name]
    return pd.DataFrame({col: pd.Series(dtype=dtype) for col, dtype in dtypes.items()})
