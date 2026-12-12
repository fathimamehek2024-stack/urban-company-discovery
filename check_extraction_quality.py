"""Audit data/extractions/extractions.csv against schema rules and codebook IDs."""

from collections import Counter
import json
from pathlib import Path

import pandas as pd

import config
import extract

ALLOWED_VALUES: dict[str, set[str]] = {
    "relevant": {"yes", "no"},
    "booking_quality": set(extract.ALLOWED_BOOKING_QUALITY),
    "rebook_status": set(extract.ALLOWED_REBOOK_STATUS),
    "rebook_window": set(extract.ALLOWED_REBOOK_WINDOW),
    "severity": {str(s) for s in extract.ALLOWED_SEVERITY} | {str(extract.CONSTRAINED_DEFAULTS["severity"])},
    "confidence": {"high", "medium", "low"},
}


def _parse_theme_ids(raw_val: object) -> tuple[list[str], bool]:
    """Parse a serialized theme_ids cell into a list of strings; flag parse errors."""
    if pd.isna(raw_val):
        return [], False
    text = str(raw_val).strip()
    if not text:
        return [], False
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return [text], True
    if isinstance(parsed, list):
        return [str(item).strip() for item in parsed], False
    return [str(parsed).strip()], True


def audit_extractions(
    extractions_path: Path = config.EXTRACTIONS_DIR / "extractions.csv",
    codebook_path: Path = config.GOLDEN_DIR / "codebook.json",
) -> None:
    """Run all 5 extraction quality checks and print a structured report."""
    df = pd.read_csv(extractions_path, dtype=str, keep_default_na=False)
    total = len(df)
    print(f"Loaded {total} records from {extractions_path}\n")

    # 1. Value counts and allowed-value validation for key schema fields
    print("=== 1. Field Value Counts & Schema Validation ===")
    for col, allowed in ALLOWED_VALUES.items():
        print(f"\n[{col}] (allowed: {sorted(allowed)})")
        counts = df[col].value_counts(dropna=False)
        for val, cnt in counts.items():
            status = "OK" if val in allowed else "INVALID"
            print(f"  {val!r:<20} {cnt:>5}  ({cnt / total * 100:5.1f}%)  [{status}]")
        unexpected = sorted(set(counts.index) - allowed)
        if unexpected:
            print(f"  -> FAIL: unexpected values found: {unexpected}")
        else:
            print("  -> PASS: all values match allowed list.")

    # 2. Invalid theme_ids check against the 9 frozen codebook IDs
    print("\n=== 2. Invalid theme_ids Check ===")
    codebook = extract.load_codebook(codebook_path)
    valid_theme_ids = {t["theme_id"] for t in codebook}
    invalid_counts: Counter[str] = Counter()
    invalid_rows = 0
    parse_error_rows = 0

    for raw_val in df["theme_ids"]:
        ids, had_parse_err = _parse_theme_ids(raw_val)
        if had_parse_err:
            parse_error_rows += 1
        bad = [tid for tid in ids if tid not in valid_theme_ids]
        if bad:
            invalid_rows += 1
            invalid_counts.update(bad)

    print(f"Valid codebook IDs ({len(valid_theme_ids)}): {sorted(valid_theme_ids)}")
    print(f"Invalid theme_id occurrences: {sum(invalid_counts.values())} across {invalid_rows} row(s)")
    if parse_error_rows:
        print(f"Rows with unparseable theme_ids JSON: {parse_error_rows}")
    if invalid_counts:
        for tid, cnt in invalid_counts.most_common():
            print(f"  {tid!r}: {cnt}")
    else:
        print("  PASS: 0 invalid theme_ids found.")

    # 3. quote_verified == False count + 5 examples
    print("\n=== 3. quote_verified == False ===")
    qv_false_mask = df["quote_verified"].str.strip().str.lower() != "true"
    qv_false_df = df[qv_false_mask]
    qv_false_count = len(qv_false_df)
    print(
        f"quote_verified == False: {qv_false_count} / {total} "
        f"({qv_false_count / total * 100:.2f}%)"
    )
    if qv_false_count > 0:
        print("First 5 examples:")
        for idx, row in enumerate(qv_false_df.head(5).itertuples(index=False), start=1):
            print(f"  {idx}. id={row.id} | source={row.source} | relevant={row.relevant}")
            print(f"     quote={row.quote!r}")
            if row.error:
                print(f"     error={row.error!r}")

    # 4. RELEVANT OVERRIDE corrections count + percentage
    print("\n=== 4. RELEVANT OVERRIDE Corrections ===")
    override_mask = df["validation_failures"].str.contains(
        "relevant overridden", case=False, na=False
    )
    override_count = int(override_mask.sum())
    print(
        f"RELEVANT OVERRIDE fired: {override_count} / {total} "
        f"({override_count / total * 100:.2f}%)"
    )

    # 5. Per-source breakdown: relevant=yes vs relevant=no
    print("\n=== 5. Per-Source Relevance Breakdown ===")
    ct = pd.crosstab(df["source"], df["relevant"])
    for col in ("yes", "no"):
        if col not in ct.columns:
            ct[col] = 0
    other_cols = [c for c in ct.columns if c not in ("yes", "no")]
    ct = ct[["yes", "no", *other_cols]]
    ct["total"] = ct.sum(axis=1)
    ct["yes_%"] = (ct["yes"] / ct["total"] * 100).round(1)
    print(ct.to_string())

    # 6. Full fallback pattern cross-referenced against error logs
    print("\n=== 6. Full Fallback Pattern & Error Cross-Reference ===")
    fallback_mask = (
        (df["relevant"] == "not_stated")
        & (df["booking_quality"] == "not_stated")
        & (df["confidence"] == "not_stated")
    )
    fallback_df = df[fallback_mask]
    error_mask = df["error"].str.strip() != ""
    error_df = df[error_mask]

    def _classify_error(err: str) -> str:
        err_low = err.lower()
        if not err_low.strip():
            return "no_error"
        if "ratelimit" in err_low or "rate_limit" in err_low or "429" in err_low:
            return "rate_limited"
        if "jsondecodeerror" in err_low or "json" in err_low or "expecting value" in err_low:
            return "json_failed"
        return "other_error"

    fallback_classes = Counter(_classify_error(e) for e in fallback_df["error"])
    all_error_classes = Counter(_classify_error(e) for e in error_df["error"])

    print(
        f"Full fallback rows (relevant=not_stated & booking_quality=not_stated & confidence=not_stated): "
        f"{len(fallback_df)} / {total} ({len(fallback_df) / total * 100:.2f}%)"
    )
    print(f"Total rows with non-empty error column: {len(error_df)}")
    print(f"Error breakdown across all error rows   : {dict(all_error_classes)}")
    print(f"Error breakdown within fallback rows    : {dict(fallback_classes)}")

    fallback_ids = list(fallback_df["id"])
    error_ids = set(error_df["id"])
    fallback_set = set(fallback_ids)
    only_fallback = sorted(fallback_set - error_ids)
    only_error = sorted(error_ids - fallback_set)

    print(f"In fallback but NO error recorded ({len(only_fallback)}): {only_fallback}")
    print(f"Has error but NOT full fallback ({len(only_error)}): {only_error}")

    print(f"\nFull fallback record IDs ({len(fallback_ids)}):")
    for row in fallback_df.itertuples(index=False):
        err_kind = _classify_error(row.error)
        print(f"  - {row.id} | source={row.source} | error_type={err_kind}")


if __name__ == "__main__":
    audit_extractions()
