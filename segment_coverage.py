"""Measure segment field coverage and cross-tabulate >=10%-coverage fields vs booking_quality."""

from pathlib import Path

import pandas as pd

import config
import extract

SEGMENT_FIELDS: tuple[str, ...] = (
    "category",
    "city",
    "household_composition",
    "housing_status",
    "discovery_channel",
    "source",
)


def analyze_segment_coverage(
    extractions_path: Path = config.EXTRACTIONS_DIR / "extractions.csv",
    min_coverage_pct: float = 10.0,
) -> None:
    """Report non-'not_stated' coverage per segment field and cross-tabulate >=10% fields."""
    df = pd.read_csv(extractions_path, dtype=str, keep_default_na=False)
    rel = df[df["relevant"].str.strip() == "yes"].copy()
    total = len(rel)
    bq_cols = list(extract.ALLOWED_BOOKING_QUALITY)

    print(f"=== Segment Field Coverage (n={total} relevant='yes' records) ===\n")
    print(f"{'Field':<24} {'Covered':>8} {'Total':>7} {'Coverage %':>11} {'Meets >=10%':>12}")
    print("-" * 66)

    qualifying_fields: list[str] = []
    for field in SEGMENT_FIELDS:
        vals = rel[field].str.strip()
        covered = int(((vals != "not_stated") & (vals != "")).sum())
        pct = round(covered / total * 100, 2) if total else 0.0
        meets = pct >= min_coverage_pct
        if meets:
            qualifying_fields.append(field)
        print(f"{field:<24} {covered:>8} {total:>7} {pct:>10.2f}% {'YES' if meets else 'NO':>12}")

    print(f"\nFields with >= {min_coverage_pct:.0f}% coverage: {qualifying_fields}")

    for field in qualifying_fields:
        print(f"\n=== {field} x booking_quality ===")
        ct = pd.crosstab(rel[field].str.strip(), rel["booking_quality"].str.strip())
        for col in bq_cols:
            if col not in ct.columns:
                ct[col] = 0
        other_cols = [c for c in ct.columns if c not in bq_cols]
        ct = ct[[*bq_cols, *other_cols]].copy()
        ct["total"] = ct.sum(axis=1)
        ct = ct.sort_values(by="total", ascending=False)
        for col in bq_cols:
            ct[f"{col}_%"] = (ct[col] / ct["total"] * 100).round(1)
        print(ct.to_string())


if __name__ == "__main__":
    analyze_segment_coverage()
