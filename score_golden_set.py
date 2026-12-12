"""Score AI extractions against the 40-record human-labelled golden set (dev vs test)."""

import json
from pathlib import Path
import re

import pandas as pd

import config

EVAL_FIELDS: tuple[str, ...] = (
    "relevant",
    "category",
    "booking_quality",
    "rebook_status",
    "theme_ids",
    "severity",
)


def _normalize_scalar(val: object, field: str) -> str:
    """Normalize scalar labels (whitespace, 'not stated' -> 'not_stated', '1.0' -> '1')."""
    if val is None or pd.isna(val):
        return "not_stated"
    s = str(val).strip()
    if not s:
        return "not_stated"
    low = s.lower()
    if low in {"not stated", "not_stated", "none", "na", "n/a"}:
        return "not_stated"
    if field == "severity":
        if re.fullmatch(r"\d+\.0+", s):
            return s.split(".")[0]
    return low


def _parse_theme_set(val: object) -> set[str]:
    """Parse either JSON array or comma/semicolon-separated theme_ids into a set."""
    if val is None or pd.isna(val):
        return set()
    s = str(val).strip()
    if not s or s.lower() in {"[]", "not_stated", "not stated", "none"}:
        return set()
    if s.startswith("["):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return {str(x).strip() for x in parsed if str(x).strip()}
        except json.JSONDecodeError:
            pass
    parts = re.split(r"[,;]+", s)
    return {p.strip() for p in parts if p.strip()}


def _score_split(merged_split: pd.DataFrame, split_name: str) -> tuple[dict, list[dict]]:
    """Compute per-field agreement and collect disagreements for a single split."""
    n = len(merged_split)
    field_scores: dict[str, dict] = {}
    disagreements: list[dict] = []

    for field in EVAL_FIELDS:
        if field == "theme_ids":
            exact_agree = 0
            overlap_or_both_empty = 0
            non_empty_records = 0
            non_empty_overlap = 0

            for row in merged_split.itertuples(index=False):
                human_set = _parse_theme_set(getattr(row, f"{field}_human"))
                ai_set = _parse_theme_set(getattr(row, f"{field}_ai"))
                is_exact = human_set == ai_set
                has_common = len(human_set & ai_set) >= 1

                if is_exact:
                    exact_agree += 1
                if is_exact or has_common:
                    overlap_or_both_empty += 1
                if human_set or ai_set:
                    non_empty_records += 1
                    if has_common:
                        non_empty_overlap += 1

                if not is_exact:
                    disagreements.append(
                        {
                            "split": split_name,
                            "id": row.id,
                            "field": field,
                            "human_label": sorted(human_set),
                            "ai_label": sorted(ai_set),
                            "partial_overlap": has_common,
                            "text": row.text,
                        }
                    )

            field_scores["theme_ids_exact"] = {
                "agree": exact_agree,
                "total": n,
                "pct": round(exact_agree / n * 100, 1) if n else 0.0,
            }
            field_scores["theme_ids_partial_overlap"] = {
                "agree_including_both_empty": overlap_or_both_empty,
                "total": n,
                "pct_including_both_empty": round(overlap_or_both_empty / n * 100, 1) if n else 0.0,
                "at_least_one_in_common_non_empty": non_empty_overlap,
                "non_empty_total": non_empty_records,
                "pct_non_empty": (
                    round(non_empty_overlap / non_empty_records * 100, 1)
                    if non_empty_records
                    else 0.0
                ),
            }
        else:
            agree = 0
            for row in merged_split.itertuples(index=False):
                human_val = _normalize_scalar(getattr(row, f"{field}_human"), field)
                ai_val = _normalize_scalar(getattr(row, f"{field}_ai"), field)
                if human_val == ai_val:
                    agree += 1
                else:
                    disagreements.append(
                        {
                            "split": split_name,
                            "id": row.id,
                            "field": field,
                            "human_label": getattr(row, f"{field}_human"),
                            "ai_label": getattr(row, f"{field}_ai"),
                            "text": row.text,
                        }
                    )
            field_scores[field] = {
                "agree": agree,
                "total": n,
                "pct": round(agree / n * 100, 1) if n else 0.0,
            }

    return {"n": n, "fields": field_scores}, disagreements


def score_golden_set(
    golden_path: Path = config.GOLDEN_DIR / "labelling_sheet.csv",
    extractions_path: Path = config.EXTRACTIONS_DIR / "extractions.csv",
    output_path: Path = config.EVALS_DIR / "golden_set_scores.json",
) -> dict:
    """Evaluate extractions.csv against labelling_sheet.csv separately for dev and test."""
    golden = pd.read_csv(golden_path, dtype=str, keep_default_na=False)
    golden = golden[golden["category"].str.strip() != "InstaHelp"].copy()
    ext = pd.read_csv(extractions_path, dtype=str, keep_default_na=False)

    ext_filtered = ext[ext["id"].isin(set(golden["id"]))].copy()
    merged = golden.merge(
        ext_filtered,
        on="id",
        how="left",
        suffixes=("_human", "_ai"),
    )
    missing_ids = merged[merged["relevant_ai"].isna()]["id"].tolist()
    if missing_ids:
        raise ValueError(f"Missing extraction rows for golden IDs: {missing_ids}")

    splits_out: dict[str, dict] = {}
    all_disagreements: list[dict] = []

    for split_name in ("dev", "test"):
        split_df = merged[merged["split"].str.strip().str.lower() == split_name].copy()
        split_res, split_disagreements = _score_split(split_df, split_name)
        splits_out[split_name] = split_res
        all_disagreements.extend(split_disagreements)

    result = {
        "golden_path": str(golden_path),
        "extractions_path": str(extractions_path),
        "splits": splits_out,
        "disagreements": all_disagreements,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print summary tables (dev and test strictly separate)
    print("=== Golden Set Evaluation (Dev vs Test Kept Separate) ===")
    for split_name, label in (
        ("test", "TEST SPLIT (Primary Evaluation)"),
        ("dev", "DEV SPLIT (Prompt-Tuning Context)"),
    ):
        s = splits_out[split_name]
        f = s["fields"]
        print(f"\n--- {label} (n={s['n']}) ---")
        print(f"{'Field':<28} {'Agree':>10} {'Rate':>8}")
        print("-" * 48)
        for field in ("relevant", "category", "booking_quality", "rebook_status", "severity"):
            st = f[field]
            print(f"{field:<28} {st['agree']:>4}/{st['total']:<5} {st['pct']:>6.1f}%")
        te = f["theme_ids_exact"]
        tp = f["theme_ids_partial_overlap"]
        print(f"{'theme_ids (exact)':<28} {te['agree']:>4}/{te['total']:<5} {te['pct']:>6.1f}%")
        print(
            f"{'theme_ids (partial/empty)':<28} "
            f"{tp['agree_including_both_empty']:>4}/{tp['total']:<5} "
            f"{tp['pct_including_both_empty']:>6.1f}%"
        )
        print(
            f"{'theme_ids (overlap non-empty)':<28} "
            f"{tp['at_least_one_in_common_non_empty']:>4}/{tp['non_empty_total']:<5} "
            f"{tp['pct_non_empty']:>6.1f}%"
        )

    print(f"\n=== Disagreements ({len(all_disagreements)} total) ===")
    for split_name in ("test", "dev"):
        sub = [d for d in all_disagreements if d["split"] == split_name]
        print(f"\n--- {split_name.upper()} Disagreements ({len(sub)}) ---")
        if not sub:
            print("  (none)")
            continue
        for idx, d in enumerate(sub, start=1):
            print(
                f"  {idx:>2}. [{d['id']}] field={d['field']} | "
                f"human={d['human_label']!r} | ai={d['ai_label']!r}"
            )
            print(f"      text={d['text']!r}")

    print(f"\nSaved full scores to {output_path}")
    return result


if __name__ == "__main__":
    score_golden_set()
