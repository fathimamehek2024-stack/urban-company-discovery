"""Build data/evals/pipeline_summary.json from existing pipeline outputs (no LLM calls)."""

import json
from pathlib import Path

import pandas as pd

import config
from bias_handling import _parse_theme_ids


def _read_json(path: Path) -> dict | list | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_pipeline_summary(
    output_path: Path = config.EVALS_DIR / "pipeline_summary.json",
) -> dict:
    """Assemble all 9 pipeline stages into a single read-only JSON for the UI."""
    raw_path = config.RAW_DIR / "raw_records.csv"
    clean_path = config.CLEAN_DIR / "clean_records.csv"
    funnel_path = config.CLEAN_DIR / "funnel.json"
    cand_path = config.GOLDEN_DIR / "candidate_themes.json"
    codebook_path = config.GOLDEN_DIR / "codebook.json"
    golden_path = config.GOLDEN_DIR / "labelling_sheet.csv"
    instahelp_path = config.GOLDEN_DIR / "instahelp_excluded.csv"
    gs_scores_path = config.EVALS_DIR / "golden_set_scores.json"
    ext_path = config.EXTRACTIONS_DIR / "extractions.csv"
    verify_path = config.EVALS_DIR / "verify_summary.json"
    bias_path = config.EVALS_DIR / "bias_report.json"
    opp_path = config.OPPORTUNITIES_DIR / "opportunity_scores.json"

    raw_df = pd.read_csv(raw_path, dtype=str, keep_default_na=False) if raw_path.exists() else pd.DataFrame()
    clean_df = pd.read_csv(clean_path, dtype=str, keep_default_na=False) if clean_path.exists() else pd.DataFrame()
    ext_df = pd.read_csv(ext_path, dtype=str, keep_default_na=False) if ext_path.exists() else pd.DataFrame()
    golden_df = pd.read_csv(golden_path, dtype=str, keep_default_na=False) if golden_path.exists() else pd.DataFrame()
    insta_df = pd.read_csv(instahelp_path, dtype=str, keep_default_na=False) if instahelp_path.exists() else pd.DataFrame()

    funnel = _read_json(funnel_path) or {}
    cand = _read_json(cand_path) or {}
    cb = _read_json(codebook_path) or {}
    gs_scores = _read_json(gs_scores_path) or {}
    verify = _read_json(verify_path) or {}
    bias = _read_json(bias_path) or {}
    opp = _read_json(opp_path) or {}

    # Stage 1: Collect
    raw_by_source = raw_df["source"].value_counts().to_dict() if not raw_df.empty else {}
    raw_total = int(len(raw_df))

    # Stage 2: Clean
    usable_count = int(funnel.get("total_relevant_for_extraction", (clean_df["excluded"] == "False").sum() if not clean_df.empty else 0))
    excluded_count = int(funnel.get("total_excluded", 0))
    excl_reasons = funnel.get("by_exclusion_reason", {})

    # Stage 3: Discover themes
    cand_list = cand if isinstance(cand, list) else cand.get("themes", cand.get("candidates", []))
    cand_count = len(cand_list)
    sample_info = cand.get("sample_by_source", {}) if isinstance(cand, dict) else {}
    sample_total = cand.get("sample_size") if isinstance(cand, dict) else None

    # Stage 4: Freeze codebook
    cb_themes = cb.get("themes", []) if isinstance(cb, dict) else []
    cb_summary = [
        {
            "theme_id": t["theme_id"],
            "name": t.get("name") or t.get("theme_name", ""),
            "node": t.get("metric_tree_node", "unclear"),
            "fit_score": t.get("fit_score"),
            "definition": t.get("definition", ""),
        }
        for t in cb_themes
    ]

    # Stage 5: Golden set
    gs_splits = gs_scores.get("splits", {})
    gs_test_n = int(gs_splits.get("test", {}).get("n", 0))
    gs_dev_n = int(gs_splits.get("dev", {}).get("n", 0))
    insta_n = int(len(insta_df))

    # Stage 6: Extract
    ext_total = int(len(ext_df))
    ext_rel_yes = int((ext_df["relevant"].str.strip() == "yes").sum()) if not ext_df.empty else 0
    ext_rel_other = ext_total - ext_rel_yes
    ext_errors = int((ext_df["error"].str.strip() != "").sum()) if not ext_df.empty else 0
    ext_model = ext_df["model"].value_counts().to_dict() if not ext_df.empty else {}
    ext_pv = ext_df["prompt_version"].value_counts().to_dict() if not ext_df.empty else {}

    # Stage 7: Verify (privacy-safe: text + source + id only)
    qv_overall = verify.get("quote_verified_overall", {})
    qv_false_bd = verify.get("quote_verified_false_breakdown", {})
    val_fail_summary = verify.get("validation_failures", {})

    clean_text_by_id = (
        dict(zip(clean_df["id"], clean_df["text"])) if not clean_df.empty else {}
    )
    pass_example = None
    fail_example = None
    if not ext_df.empty:
        qv_true_rows = ext_df[
            (ext_df["quote_verified"].str.strip().str.lower() == "true")
            & (ext_df["quote"].str.strip() != "not_stated")
            & (ext_df["source"] == "play_store")
        ]
        for r in qv_true_rows.head(15).itertuples(index=False):
            src_txt = clean_text_by_id.get(r.id, "")
            if src_txt and 40 <= len(src_txt) <= 280 and r.quote.lower() in src_txt.lower():
                pass_example = {
                    "id": r.id,
                    "source": r.source,
                    "text": src_txt,
                    "quote": r.quote,
                    "quote_verified": True,
                }
                break

        qv_fail_rows = ext_df[
            (ext_df["quote_verified"].str.strip().str.lower() == "false")
            & (~ext_df["quote"].str.strip().isin(["", "not_stated", "unknown"]))
        ]
        for r in qv_fail_rows.head(5).itertuples(index=False):
            src_txt = clean_text_by_id.get(r.id, "")
            if src_txt:
                fail_example = {
                    "id": r.id,
                    "source": r.source,
                    "text": src_txt,
                    "quote": r.quote,
                    "quote_verified": False,
                }
                break

    # Stage 8: Bias handling
    rebook_base = opp.get("rebook_baseline", {})
    known_n = int(rebook_base.get("known_rebook_n", 0))
    dnr_k = int(rebook_base.get("did_not_rebook_k", 0))
    dnr_pct = round(dnr_k / known_n * 100, 1) if known_n else 0.0
    bq_overall = bias.get("booking_quality_overall", {})
    diversion_proxy = bias.get("diversion_signal_proxy", {})

    # Stage 9: Score
    opp_themes = opp.get("themes", [])
    reliable_themes = [t for t in opp_themes if t.get("reliability") == "reliable"]

    # Explicit count mismatches
    mismatches = []
    if usable_count != ext_rel_yes:
        non_yes = ext_df[ext_df["relevant"].str.strip() != "yes"][["id", "source", "relevant"]].to_dict(orient="records")
        mismatches.append(
            {
                "description": (
                    f"{usable_count:,} records marked usable after cleaning vs "
                    f"{ext_rel_yes:,} marked relevant='yes' in extraction "
                    f"({ext_rel_other} record(s) with non-'yes' relevance)."
                ),
                "usable_count": usable_count,
                "relevant_yes_count": ext_rel_yes,
                "details": non_yes,
            }
        )
    if gs_dev_n != gs_test_n or insta_n > 0:
        mismatches.append(
            {
                "description": (
                    f"Golden set started at {gs_dev_n + gs_test_n + insta_n} records "
                    f"(20 dev / 20 test); {insta_n} InstaHelp record was excluded from scoring, "
                    f"leaving dev n={gs_dev_n} and test n={gs_test_n}."
                ),
                "dev_n": gs_dev_n,
                "test_n": gs_test_n,
                "excluded_instahelp": insta_n,
            }
        )

    stages = [
        {
            "step": 1,
            "name": "Collect",
            "has_data": raw_total > 0,
            "card_metric": f"{raw_total:,} raw posts" if raw_total else "Not yet measured",
            "what_happens": "Ingests public customer feedback from Play Store, App Store, Reddit, and Kaggle into a single versioned raw_records table.",
            "how_checked": "Checks required columns, source names, and dataset version stamp across all ingested sources.",
            "what_cannot_tell": "Public posts over-represent vocal users and miss silent customers who never review online.",
            "evidence": {
                "raw_total": raw_total,
                "by_source": {str(k): int(v) for k, v in raw_by_source.items()},
            },
        },
        {
            "step": 2,
            "name": "Clean",
            "has_data": usable_count > 0,
            "card_metric": f"{usable_count:,} usable" if usable_count else "Not yet measured",
            "what_happens": "Tags duplicate, too-short (<5 words), spam, and off-topic posts non-destructively without deleting rows.",
            "how_checked": "Logs every exclusion reason and per-source before/after counts into funnel.json.",
            "what_cannot_tell": "Rule-based cleaning cannot judge subtle context; fine-grained relevance is checked later.",
            "evidence": {
                "total_rows": int(funnel.get("total_rows", len(clean_df))),
                "usable_count": usable_count,
                "excluded_count": excluded_count,
                "by_exclusion_reason": excl_reasons,
                "by_source": funnel.get("by_source", {}),
            },
        },
        {
            "step": 3,
            "name": "Discover themes",
            "has_data": cand_count > 0,
            "card_metric": f"{cand_count} candidates" if cand_count else "Not yet measured",
            "what_happens": "Draws a proportional stratified sample across sources and prompts the LLM to propose candidate themes mapped to journey nodes N1–N4.",
            "how_checked": "Caches every batch call by hash and merges near-duplicate theme proposals into candidate_themes.json.",
            "what_cannot_tell": "Raw LLM theme proposals are exploratory and noisy until reviewed and consolidated by a human.",
            "evidence": {
                "sample_size": sample_total if sample_total is not None else "Not yet measured",
                "sample_by_source": sample_info,
                "candidate_count": cand_count,
                "top_candidates": [
                    {
                        "theme_name": c.get("theme_name", ""),
                        "node": c.get("metric_tree_node", "unclear"),
                        "proposal_count": c.get("proposal_count", 1),
                    }
                    for c in cand_list[:10]
                ],
            },
        },
        {
            "step": 4,
            "name": "Freeze codebook",
            "has_data": len(cb_summary) > 0,
            "card_metric": f"{len(cb_summary)} themes" if cb_summary else "Not yet measured",
            "what_happens": "Consolidates candidate proposals into 9 frozen themes with explicit include/exclude rules, journey nodes, and product-fit scores.",
            "how_checked": "Locks theme IDs in codebook.json so downstream extraction can only assign from this fixed list.",
            "what_cannot_tell": "Any customer issue outside the 9 frozen themes remains untagged and requires manual gap inspection.",
            "evidence": {"theme_count": len(cb_summary), "themes": cb_summary},
        },
        {
            "step": 5,
            "name": "Golden set",
            "has_data": bool(gs_splits),
            "card_metric": f"test n={gs_test_n} · dev n={gs_dev_n}" if gs_splits else "Not yet measured",
            "what_happens": "Scores AI extractions against hand-labelled golden records split into dev (tuning context) and held-out test (the real evaluation).",
            "how_checked": "Computes per-field agreement (counts and %) separately for dev and test, keeping exact and partial theme matches separate.",
            "what_cannot_tell": "Small sample sizes (n=20 test, n=19 dev) give directional accuracy rather than tight confidence bounds.",
            "evidence": {
                "splits": gs_splits,
                "excluded_instahelp": insta_n,
            },
        },
        {
            "step": 6,
            "name": "Extract",
            "has_data": ext_total > 0,
            "card_metric": f"{ext_rel_yes:,} relevant" if ext_total else "Not yet measured",
            "what_happens": "Runs temperature=0, schema-constrained LLM extraction over all records marked usable, with disk caching and rate-limit retries.",
            "how_checked": "Enforces allowed enum lists, flags logical contradictions, and recovers failed rate-limited rows via retry_failed.py.",
            "what_cannot_tell": "Extraction quality depends on what reviewers explicitly wrote; unstated outcomes remain 'unknown' or 'not_stated'.",
            "evidence": {
                "total_extracted": ext_total,
                "relevant_yes": ext_rel_yes,
                "relevant_other": ext_rel_other,
                "errors_remaining": ext_errors,
                "models": ext_model,
                "prompt_versions": ext_pv,
            },
        },
        {
            "step": 7,
            "name": "Verify",
            "has_data": bool(qv_overall),
            "card_metric": f"{qv_overall.get('true_pct', 0):.1f}% quotes" if qv_overall else "Not yet measured",
            "what_happens": "Audits every extracted quote word-for-word against the original review text and summarizes validation overrides and contradictions.",
            "how_checked": "Normalizes typography and verifies contiguous verbatim match (quote_verified), logging any mismatches or fallback rows.",
            "what_cannot_tell": "A verbatim quote confirms text grounding, not that every inferred field in the row is error-free.",
            "evidence": {
                "quote_verified_overall": qv_overall,
                "quote_verified_false_breakdown": qv_false_bd,
                "validation_failures": val_fail_summary,
                "pass_example": pass_example,
                "fail_example": fail_example,
            },
        },
        {
            "step": 8,
            "name": "Bias handling",
            "has_data": bool(bias),
            "card_metric": f"{known_n} known outcomes" if known_n else "Not yet measured",
            "what_happens": "Quantifies source complaint skew, known booking-outcome sparsity, diversion lower bounds, and zero-theme coverage gaps.",
            "how_checked": "Separates records with known outcomes from unknown ones and labels diversion counts strictly as lower bounds.",
            "what_cannot_tell": "This is not Urban Company's real repeat rate. Silent non-returners who had a fine booking rarely post online.",
            "evidence": {
                "total_relevant_yes": int(bias.get("total_relevant_yes", ext_rel_yes)),
                "known_outcome_n": known_n,
                "non_rebook_count": dnr_k,
                "non_rebook_share_pct": dnr_pct,
                "booking_quality_overall": bq_overall,
                "diversion_lower_bound": diversion_proxy,
                "theme_coverage": bias.get("theme_coverage", {}),
            },
        },
        {
            "step": 9,
            "name": "Score",
            "has_data": len(opp_themes) > 0,
            "card_metric": f"{len(reliable_themes)}/{len(opp_themes)} reliable" if opp_themes else "Not yet measured",
            "what_happens": "Computes theme frequency, severity, stated-reason share, and exploratory non-rebook association with Wilson 95% CIs, keeping product fit separate.",
            "how_checked": "Flags themes with <15 known outcomes as 'unreliable -- insufficient n' and runs an equal-weight sensitivity check.",
            "what_cannot_tell": "Frequency and association in public feedback do not establish causation or replace internal telemetry.",
            "evidence": {
                "themes": opp_themes,
                "sensitivity_check": opp.get("sensitivity_check", {}),
            },
        },
    ]

    summary = {
        "dataset_version": config.DATASET_VERSION,
        "total_stages": len(stages),
        "usable_records_count": usable_count,
        "relevant_yes_count": ext_rel_yes,
        "count_mismatches": mismatches,
        "stages": stages,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Built {output_path} ({len(stages)} stages, {len(mismatches)} count mismatch(es) noted)")
    return summary


if __name__ == "__main__":
    build_pipeline_summary()
