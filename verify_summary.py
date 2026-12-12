"""Generate verification summary report from data/extractions/extractions.csv."""

from collections import Counter
import json
from pathlib import Path

import pandas as pd

import config

CONSTRAINED_FIELD_PREFIXES = (
    "booking_quality=",
    "rebook_status=",
    "rebook_window=",
    "severity=",
)


def _classify_failure(item: str) -> str:
    """Classify a single validation_failures entry into one of 4 buckets."""
    s = item.strip()
    low = s.lower()
    if "relevant overridden" in low:
        return "RELEVANT OVERRIDE"
    if s.startswith("CONTRADICTION:"):
        return "CONTRADICTION"
    if any(s.startswith(prefix) for prefix in CONSTRAINED_FIELD_PREFIXES):
        return "null-field defaults"
    return "other"


def build_verify_summary(
    extractions_path: Path = config.EXTRACTIONS_DIR / "extractions.csv",
    output_path: Path = config.EVALS_DIR / "verify_summary.json",
) -> dict:
    """Compute all verification metrics, print report, and save JSON summary."""
    df = pd.read_csv(extractions_path, dtype=str, keep_default_na=False)
    total = len(df)

    # 1. Overall and per-source quote_verified rate
    qv_true_mask = df["quote_verified"].str.strip().str.lower() == "true"
    qv_true = int(qv_true_mask.sum())
    qv_false = total - qv_true

    overall_qv = {
        "total": total,
        "true_count": qv_true,
        "false_count": qv_false,
        "true_pct": round(qv_true / total * 100, 2) if total else 0.0,
        "false_pct": round(qv_false / total * 100, 2) if total else 0.0,
    }

    per_source_qv: dict[str, dict] = {}
    for src, grp in df.groupby("source", sort=True):
        src_total = len(grp)
        src_true = int((grp["quote_verified"].str.strip().str.lower() == "true").sum())
        src_false = src_total - src_true
        per_source_qv[str(src)] = {
            "total": src_total,
            "true_count": src_true,
            "false_count": src_false,
            "true_pct": round(src_true / src_total * 100, 2) if src_total else 0.0,
            "false_pct": round(src_false / src_total * 100, 2) if src_total else 0.0,
        }

    # 2. Breakdown of quote_verified == False rows
    qv_false_df = df[~qv_true_mask]
    no_quote_mask = qv_false_df["quote"].str.strip().isin(["not_stated", "unknown", ""])
    qv_false_not_stated = int(no_quote_mask.sum())
    qv_false_actual_quote = int((~no_quote_mask).sum())
    actual_quote_examples = [
        {"id": r.id, "source": r.source, "quote": r.quote}
        for r in qv_false_df[~no_quote_mask].head(5).itertuples(index=False)
    ]

    quote_false_breakdown = {
        "total_false": qv_false,
        "quote_not_stated": qv_false_not_stated,
        "actual_quote_failed": qv_false_actual_quote,
        "actual_quote_examples": actual_quote_examples,
    }

    # 3. validation_failures breakdown
    category_counts: Counter[str] = Counter(
        {"RELEVANT OVERRIDE": 0, "CONTRADICTION": 0, "null-field defaults": 0, "other": 0}
    )
    rows_with_failures = 0
    total_failures = 0

    for raw_vf in df["validation_failures"]:
        text = raw_vf.strip()
        if not text:
            continue
        rows_with_failures += 1
        for part in text.split("; "):
            part = part.strip()
            if not part:
                continue
            total_failures += 1
            category_counts[_classify_failure(part)] += 1

    validation_summary = {
        "rows_with_failures": rows_with_failures,
        "total_failures_fired": total_failures,
        "by_category": dict(category_counts),
    }

    # 4. Completeness of prompt_version and model
    missing_pv = df[df["prompt_version"].str.strip() == ""]["id"].tolist()
    missing_model = df[df["model"].str.strip() == ""]["id"].tolist()
    metadata_completeness = {
        "all_rows_complete": (len(missing_pv) == 0 and len(missing_model) == 0),
        "missing_prompt_version_count": len(missing_pv),
        "missing_model_count": len(missing_model),
        "prompt_versions": df["prompt_version"].value_counts().to_dict(),
        "models": df["model"].value_counts().to_dict(),
    }

    summary = {
        "extractions_path": str(extractions_path),
        "total_records": total,
        "quote_verified_overall": overall_qv,
        "quote_verified_by_source": per_source_qv,
        "quote_verified_false_breakdown": quote_false_breakdown,
        "validation_failures": validation_summary,
        "metadata_completeness": metadata_completeness,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print clean report
    print(f"=== Extraction Verification Summary ({total} records) ===\n")
    print("1. Quote Verification Rate")
    print(
        f"   Overall : {qv_true}/{total} True ({overall_qv['true_pct']}%) | "
        f"{qv_false}/{total} False ({overall_qv['false_pct']}%)"
    )
    print("   Per source:")
    for src, stats in per_source_qv.items():
        print(
            f"     - {src:<16} {stats['true_count']:>4}/{stats['total']:<4} True ({stats['true_pct']:>5.1f}%) | "
            f"{stats['false_count']:>3} False ({stats['false_pct']:>5.1f}%)"
        )

    print("\n2. quote_verified == False Breakdown")
    print(f"   Total False               : {qv_false}")
    print(f"   quote == 'not_stated'     : {qv_false_not_stated} (expected, no quote to verify)")
    print(f"   Actual quote failed check : {qv_false_actual_quote} (real verification mismatch)")
    if actual_quote_examples:
        print("   Sample actual quotes that failed verification:")
        for ex in actual_quote_examples:
            print(f"     - {ex['id']} ({ex['source']}): {ex['quote']!r}")

    print("\n3. Validation Failures")
    print(f"   Rows with >=1 failure : {rows_with_failures}")
    print(f"   Total failures fired  : {total_failures}")
    for cat, cnt in category_counts.items():
        print(f"     - {cat:<20}: {cnt}")

    print("\n4. Metadata Completeness (prompt_version & model)")
    print(f"   All rows non-null     : {metadata_completeness['all_rows_complete']}")
    print(f"   Missing prompt_version: {len(missing_pv)}")
    print(f"   Missing model         : {len(missing_model)}")
    print(f"   prompt_versions       : {metadata_completeness['prompt_versions']}")
    print(f"   models                : {metadata_completeness['models']}")
    print(f"\nSaved report to {output_path}")

    return summary


if __name__ == "__main__":
    build_verify_summary()
