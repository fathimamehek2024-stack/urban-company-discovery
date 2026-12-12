"""Structured LLM extraction over clean_records.csv using frozen codebook.json."""

import argparse
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

import config

# Re-use the same brand-matching patterns the cleaning stage uses, so the override
# logic in run_extraction() is exactly consistent with what clean.py already decided.
from clean import CURATED_UC_SOURCES, NON_UC_BRAND_PATTERN, UC_BRAND_PATTERN

SCHEMA_FIELDS: list[str] = [
    "relevant",
    "category",
    "city",
    "household_composition",
    "housing_status",
    "discovery_channel",
    "booking_quality",
    "rebook_status",
    "rebook_window",
    "next_need_mentioned",
    "who_turned_to",
    "expectation_after_service",
    "reason_stated",
    "diversion_signal",
    "theme_ids",
    "severity",
    "confidence",
    "quote",
]

ALLOWED_BOOKING_QUALITY: tuple[str, ...] = ("fine", "problem", "out_of_metric", "unclear")
ALLOWED_REBOOK_STATUS: tuple[str, ...] = ("rebooked", "did_not_rebook", "unknown")
ALLOWED_REBOOK_WINDOW: tuple[str, ...] = (
    "within_90_days",
    "after_90_days",
    "timing_unknown",
    "not_stated",
)
ALLOWED_SEVERITY: tuple[int, ...] = (1, 2, 3)

CONSTRAINED_DEFAULTS: dict[str, object] = {
    "booking_quality": "unclear",
    "rebook_status": "unknown",
    "rebook_window": "not_stated",
    "severity": "not_stated",
}

SYSTEM_PROMPT = (
    "You are an expert qualitative data extractor analyzing public customer feedback about "
    "Urban Company (home services). Extract ONLY what is explicitly stated or strongly "
    "evidenced in the text. Never guess or fabricate details; use 'not_stated' or 'unknown' "
    "whenever a field is not mentioned. Always respond with valid JSON only."
)


def load_codebook(codebook_path: Path = config.GOLDEN_DIR / "codebook.json") -> list[dict]:
    """Load and normalize theme definitions from codebook.json."""
    if not codebook_path.exists():
        raise FileNotFoundError(
            f"Codebook not found at {codebook_path}. Freeze your 9-theme codebook there before running extract.py."
        )
    raw = json.loads(codebook_path.read_text(encoding="utf-8"))
    items = raw.get("themes", raw) if isinstance(raw, dict) else raw
    if not isinstance(items, list) or not items:
        raise ValueError(f"Codebook at {codebook_path} must contain a non-empty list of themes.")

    normalized: list[dict] = []
    for idx, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue
        theme_id = str(item.get("theme_id") or item.get("id") or f"T{idx}").strip()
        theme_name = str(item.get("theme_name") or item.get("name") or "").strip()
        definition = str(
            item.get("definition") or item.get("one_line_definition") or item.get("description") or ""
        ).strip()
        node = str(item.get("metric_tree_node") or item.get("node") or "unclear").strip()
        normalized.append(
            {
                "theme_id": theme_id,
                "theme_name": theme_name,
                "definition": definition,
                "metric_tree_node": node,
            }
        )
    return normalized


def build_extraction_prompt(text: str, codebook: list[dict]) -> str:
    """Build the per-record extraction prompt using config.CATEGORIES and codebook themes."""
    allowed_categories = ", ".join([*config.CATEGORIES, "not_stated"])
    theme_lines = "\n".join(
        f'- "{t["theme_id"]}": {t["theme_name"]} [{t["metric_tree_node"]}] — {t["definition"]}'
        for t in codebook
    )
    allowed_theme_ids = ", ".join(t["theme_id"] for t in codebook)

    return (
        "Extract structured fields from the customer feedback below into a single JSON object.\n"
        "Use 'not_stated' (or 'unknown' where appropriate) if a field is not explicitly mentioned — "
        "NEVER force a guess.\n\n"
        "Allowed themes (assign ONLY from these theme_ids, or [] if none apply):\n"
        f"{theme_lines}\n\n"
        "Return a JSON object with these exact keys:\n"
        '- "relevant": "yes" if the text is about Urban Company in ANY way — a booking, service,'
        ' professional, the app, support, pricing, or any customer experience with UC, even a single'
        ' short sentence with no category or outcome detail. Mark "no" ONLY if the text is entirely'
        ' unrelated to Urban Company (e.g. spam, mentions only a different company, or has no service'
        ' content whatsoever). Brevity or missing detail is NOT a reason to mark "no".\n'
        '  Examples of RELEVANT records (short and lacking detail, but still relevant=yes):\n'
        '  - "Good and fast service as well as clean. Excellent" -> relevant: yes\n'
        '  - "Poor service. Very poor service never buy again any service or product" -> relevant: yes\n'
        '  - "Great services. Great range of services" -> relevant: yes\n'
        '  Mark relevant="no" ONLY for text that is NOT about Urban Company at all'
        ' (spam, unrelated topics, a different company with no UC mention).\n'
        f'- "category": one of [{allowed_categories}]\n'
        '- "city": city name if stated, else "not_stated"\n'
        '- "household_composition": e.g. family, couple, single, roommates, or "not_stated"\n'
        '- "housing_status": e.g. rented, owned, apartment, independent_house, or "not_stated"\n'
        '- "discovery_channel": how they found UC (e.g. friend, ad, app_store, google), or "not_stated"\n'
        '- "booking_quality": MUST be EXACTLY one of ["fine", "problem", "out_of_metric", "unclear"] — use nothing else\n'
        '- "rebook_status": MUST be EXACTLY one of ["rebooked", "did_not_rebook", "unknown"] — use nothing else\n'
        '- "rebook_window": MUST be EXACTLY one of ["within_90_days", "after_90_days", "timing_unknown", "not_stated"] — use nothing else\n'
        '- "next_need_mentioned": next home service need mentioned, or "not_stated"\n'
        '- "who_turned_to": alternative turned to (e.g. "local_provider", "competitor", "family_or_neighbour", "diy", "none"), or "not_stated"\n'
        '- "expectation_after_service": what customer expected next (e.g. "warranty_support", "refund", "smooth_repeat", "none"), or "not_stated"\n'
        '- "reason_stated": concise reason for satisfaction/dissatisfaction/churn, or "not_stated"\n'
        '- "diversion_signal": "yes", "no", or "not_stated" (whether customer diverted to an alternative or abandoned)\n'
        f'- "theme_ids": JSON array of matching IDs from [{allowed_theme_ids}] (empty [] if none)\n'
        '- "severity": MUST be EXACTLY the integer 1, 2, or 3 (1=minor, 2=moderate, 3=severe; integer only, NOT a word)\n'
        '- "confidence": "high", "medium", or "low"\n'
        '- "quote": single contiguous verbatim substring copied from the feedback without "..." ellipses, or "not_stated"\n\n'
        f'Feedback:\n"""\n{text}\n"""'
    )


def get_cache_path(record_id: str, prompt_version: str | None = None) -> Path:
    """Return deterministic cache file path keyed by record_id + prompt_version."""
    resolved_version = config.PROMPT_VERSION if prompt_version is None else prompt_version
    safe_key = re.sub(r"[^a-zA-Z0-9._-]", "_", config.cache_key(record_id, resolved_version))
    return config.CACHE_DIR / f"extract_{safe_key}.json"


def validate_and_normalize_extraction(
    raw_obj: dict, valid_theme_ids: set[str]
) -> tuple[dict, list[str]]:
    """Validate constrained fields, normalize extracted JSON, and return (normalized, validation_failures)."""
    out: dict = {}
    validation_failures: list[str] = []

    for field in SCHEMA_FIELDS:
        val = raw_obj.get(field)
        if field == "theme_ids":
            if isinstance(val, list):
                cleaned = [str(x).strip() for x in val if str(x).strip() in valid_theme_ids]
                out[field] = list(dict.fromkeys(cleaned))
            elif isinstance(val, str) and val.strip() in valid_theme_ids:
                out[field] = [val.strip()]
            else:
                out[field] = []
        elif field == "booking_quality":
            sval = "" if val is None else str(val).strip()
            if sval in ALLOWED_BOOKING_QUALITY:
                out[field] = sval
            else:
                validation_failures.append(f"booking_quality={val!r}")
                out[field] = CONSTRAINED_DEFAULTS[field]
        elif field == "rebook_status":
            sval = "" if val is None else str(val).strip()
            if sval in ALLOWED_REBOOK_STATUS:
                out[field] = sval
            else:
                validation_failures.append(f"rebook_status={val!r}")
                out[field] = CONSTRAINED_DEFAULTS[field]
        elif field == "rebook_window":
            sval = "" if val is None else str(val).strip()
            if sval in ALLOWED_REBOOK_WINDOW:
                out[field] = sval
            else:
                validation_failures.append(f"rebook_window={val!r}")
                out[field] = CONSTRAINED_DEFAULTS[field]
        elif field == "severity":
            if isinstance(val, int) and not isinstance(val, bool) and val in ALLOWED_SEVERITY:
                out[field] = val
            else:
                validation_failures.append(f"severity={val!r}")
                out[field] = CONSTRAINED_DEFAULTS[field]
        else:
            if val is None or (isinstance(val, str) and not val.strip()):
                out[field] = "not_stated"
            else:
                out[field] = str(val).strip()

    # Logical-contradiction check: relevant="no" but theme_ids or booking_quality suggest UC content.
    # This means the model contradicted itself — flag for review without altering the values.
    if out.get("relevant") == "no":
        has_themes = bool(out.get("theme_ids"))
        has_booking_signal = out.get("booking_quality") not in ("unclear", None, "")
        if has_themes or has_booking_signal:
            contradiction_parts = []
            if has_themes:
                contradiction_parts.append(f"theme_ids={out['theme_ids']!r}")
            if has_booking_signal:
                contradiction_parts.append(f"booking_quality={out.get('booking_quality')!r}")
            validation_failures.append(
                "CONTRADICTION: relevant='no' but " + ", ".join(contradiction_parts)
            )

    return out, validation_failures


def _normalize_for_quote_match(s: str) -> str:
    """Normalize typography, punctuation spacing, and whitespace for verbatim quote matching."""
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("‘", "'").replace("’", "'").replace("‚", "'").replace("‛", "'")
    s = s.replace("“", '"').replace("”", '"').replace("„", '"').replace("‟", '"')
    s = s.replace("–", "-").replace("—", "-").replace("−", "-")
    s = re.sub(r"\s+([.,!?;:])", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def verify_quote(quote: str, text: str) -> bool:
    """Return True if quote (or its ellipsis-separated segments) appears verbatim in text in order.

    Handles LLM-introduced enclosing quotation marks (straight or curly) by stripping them
    from the normalized quote before matching — the source text never has them.
    """
    if not quote or quote in {"not_stated", "unknown"}:
        return False
    norm_text = _normalize_for_quote_match(text)
    norm_quote = _normalize_for_quote_match(quote)
    if not norm_quote:
        return False

    # Strip enclosing straight/curly quotation marks the LLM may have added.
    # After _normalize_for_quote_match, all quotation marks are ' or ".
    norm_quote = norm_quote.strip("'\"")
    if not norm_quote:
        return False

    # Support ellipsis-bridged quotes (e.g. "part one... part two" or "…")
    segments = [
        seg.strip(" .")
        for seg in re.split(r"\.{3,}|…", norm_quote)
        if seg.strip(" .")
    ]
    if not segments:
        return False

    cursor = 0
    for seg in segments:
        pos = norm_text.find(seg, cursor)
        if pos == -1:
            return False
        cursor = pos + len(seg)
    return True


def _format_exception_detail(exc: Exception) -> str:
    """Format an API or parsing exception with its full response body when available."""
    parts = [f"{type(exc).__name__}: {exc}"]
    response = getattr(exc, "response", None)
    resp_text = getattr(response, "text", None) if response is not None else None
    body = getattr(exc, "body", None)
    if resp_text:
        parts.append(f"response_text={resp_text}")
    elif body is not None:
        parts.append(f"body={body!r}")
    return " | ".join(parts)


def extract_single_record(
    client: OpenAI,
    record_id: str,
    text: str,
    codebook: list[dict],
    valid_theme_ids: set[str],
    max_retries: int = 5,
    prompt_version: str | None = None,
    model: str | None = None,
) -> tuple[dict, list[str], bool]:
    """Extract schema for one record, returning (normalized_dict, validation_failures, from_cache)."""
    resolved_version = config.PROMPT_VERSION if prompt_version is None else prompt_version
    resolved_model = config.LLM_MODEL if model is None else model
    cache_path = get_cache_path(record_id, resolved_version)
    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            cached = None
        if (
            isinstance(cached, dict)
            and cached.get("prompt_version") == resolved_version
            and isinstance(cached.get("extraction"), dict)
        ):
            # Re-validate cached data against current allowed-value lists
            normalized, failures = validate_and_normalize_extraction(
                cached["extraction"], valid_theme_ids
            )
            return normalized, failures, True

    prompt = build_extraction_prompt(text, codebook)
    last_err: Exception | None = None

    for attempt in range(max_retries):
        use_json_mode = attempt < max_retries - 1
        kwargs: dict = {
            "model": resolved_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "max_tokens": 1200,
        }
        if use_json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            resp = client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content or "{}"
            if not use_json_mode:
                match = re.search(r"\{.*\}", content, flags=re.DOTALL)
                if match:
                    content = match.group(0)
            parsed = json.loads(content)
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
            normalized, failures = validate_and_normalize_extraction(parsed, valid_theme_ids)

            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(
                    {
                        "id": record_id,
                        "prompt_version": resolved_version,
                        "model": resolved_model,
                        "validation_failures": failures,
                        "extraction": normalized,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            return normalized, failures, False

        except RateLimitError as exc:
            detail = _format_exception_detail(exc)
            last_err = detail
            print(
                f"[API ERROR] {record_id} attempt {attempt + 1}/{max_retries}: {detail}",
                flush=True,
            )
            wait_s = min(60.0, 2.0 * (2**attempt))
            time.sleep(wait_s)
        except (APITimeoutError, APIConnectionError, InternalServerError) as exc:
            detail = _format_exception_detail(exc)
            last_err = detail
            print(
                f"[API ERROR] {record_id} attempt {attempt + 1}/{max_retries}: {detail}",
                flush=True,
            )
            wait_s = min(30.0, 1.5 * (2**attempt))
            time.sleep(wait_s)
        except (BadRequestError, json.JSONDecodeError, ValueError) as exc:
            detail = _format_exception_detail(exc)
            last_err = detail
            print(
                f"[API ERROR] {record_id} attempt {attempt + 1}/{max_retries}: {detail}",
                flush=True,
            )
            time.sleep(0.5)

    raise RuntimeError(f"Failed after {max_retries} retries: {last_err}")


def build_extraction_row(
    rec_id: str,
    rec_source: str,
    rec_text: str,
    extracted: dict,
    val_failures: list[str],
    prompt_version: str = config.PROMPT_VERSION,
    model: str = config.LLM_MODEL,
) -> dict:
    """Apply source-aware relevance override, verify quote, and build a CSV output row."""
    # Make a shallow copy so callers/cache dicts aren't mutated unexpectedly.
    final_extracted = dict(extracted)
    final_failures = list(val_failures)

    # Curated UC sources (play_store, app_store, kaggle_reviews) are pre-filtered by
    # clean.py. If the LLM says irrelevant, override to "yes" UNLESS the text names a
    # specific non-UC company without any Urban Company/UC mention.
    if (
        final_extracted.get("relevant") == "no"
        and rec_source in CURATED_UC_SOURCES
        and not (
            NON_UC_BRAND_PATTERN.search(rec_text)
            and not UC_BRAND_PATTERN.search(rec_text)
        )
    ):
        final_extracted["relevant"] = "yes"
        override_note = (
            "relevant overridden: model said no, but cleaning stage "
            "already confirmed this source/record is on-topic"
        )
        final_failures.append(override_note)
        print(f"[RELEVANT OVERRIDE] {rec_id}: {override_note}", flush=True)

    quote_verified = verify_quote(final_extracted["quote"], rec_text)
    row = {
        "id": rec_id,
        "source": rec_source,
        "schema_json": json.dumps(final_extracted, ensure_ascii=False),
        "prompt_version": prompt_version,
        "model": model,
        "quote_verified": quote_verified,
        "validation_failures": "; ".join(final_failures),
        "error": "",
    }
    for field in SCHEMA_FIELDS:
        val = final_extracted[field]
        row[field] = json.dumps(val) if field == "theme_ids" else val
    return row


def run_extraction(
    input_path: Path = config.CLEAN_DIR / "clean_records.csv",
    codebook_path: Path = config.GOLDEN_DIR / "codebook.json",
    output_path: Path = config.EXTRACTIONS_DIR / "extractions.csv",
    batch_size: int = 20,
    delay_seconds: float = 0.25,
    batch_pause_seconds: float = 1.0,
    limit: int | None = None,
) -> dict:
    """Run extraction across all relevant clean_records and write extractions.csv."""
    api_key = config.get_llm_api_key()

    codebook = load_codebook(codebook_path)
    valid_theme_ids = {t["theme_id"] for t in codebook}

    df = pd.read_csv(input_path, dtype={"id": "string", "source": "string", "text": "string"})
    relevant = df[df["excluded"] == False].copy()  # noqa: E712
    if limit is not None:
        relevant = relevant.head(limit)

    client = OpenAI(api_key=api_key, base_url=config.LLM_BASE_URL)
    total = len(relevant)
    from_cache_count = 0
    new_calls_count = 0
    validation_failure_count = 0
    failed_records: list[dict[str, str]] = []
    rows: list[dict] = []

    for idx, rec in enumerate(relevant.itertuples(index=False), start=1):
        rec_id = str(rec.id)
        rec_text = "" if pd.isna(rec.text) else str(rec.text)

        try:
            extracted, val_failures, from_cache = extract_single_record(
                client=client,
                record_id=rec_id,
                text=rec_text,
                codebook=codebook,
                valid_theme_ids=valid_theme_ids,
                prompt_version=config.PROMPT_VERSION,
                model=config.LLM_MODEL,
            )
            if val_failures:
                validation_failure_count += len(val_failures)
                print(
                    f"[VALIDATION FAILURE] {rec_id}: {', '.join(val_failures)}",
                    flush=True,
                )
            if from_cache:
                from_cache_count += 1
            else:
                new_calls_count += 1
                if delay_seconds > 0:
                    time.sleep(delay_seconds)
                if idx % batch_size == 0 and batch_pause_seconds > 0:
                    time.sleep(batch_pause_seconds)

            row = build_extraction_row(
                rec_id=rec_id,
                rec_source=str(rec.source),
                rec_text=rec_text,
                extracted=extracted,
                val_failures=val_failures,
                prompt_version=config.PROMPT_VERSION,
                model=config.LLM_MODEL,
            )
            rows.append(row)

        except Exception as exc:
            failed_records.append({"id": rec_id, "error": str(exc)})
            row = {
                "id": rec_id,
                "source": str(rec.source),
                "schema_json": "",
                "prompt_version": config.PROMPT_VERSION,
                "model": config.LLM_MODEL,
                "quote_verified": False,
                "validation_failures": "",
                "error": str(exc),
            }
            for field in SCHEMA_FIELDS:
                row[field] = "[]" if field == "theme_ids" else "not_stated"
            rows.append(row)

        if idx % 100 == 0 or idx == total:
            print(
                f"Progress: {idx}/{total} | cache={from_cache_count} | "
                f"new_calls={new_calls_count} | val_failures={validation_failure_count} | "
                f"failed={len(failed_records)}",
                flush=True,
            )

    out_df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False, encoding="utf-8")

    return {
        "total_processed": total,
        "from_cache": from_cache_count,
        "new_calls": new_calls_count,
        "validation_failure_count": validation_failure_count,
        "failed_records": failed_records,
        "output_path": str(output_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run structured LLM extraction on clean_records.csv")
    parser.add_argument("--batch-size", type=int, default=20, help="Records per batch pause")
    parser.add_argument("--delay", type=float, default=0.25, help="Seconds to wait after each API call")
    parser.add_argument("--batch-pause", type=float, default=1.0, help="Extra seconds to wait every batch")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on records for testing")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = run_extraction(
        batch_size=args.batch_size,
        delay_seconds=args.delay,
        batch_pause_seconds=args.batch_pause,
        limit=args.limit,
    )
    print("\n=== Extraction Summary ===")
    print(f"Total processed    : {summary['total_processed']}")
    print(f"From cache         : {summary['from_cache']}")
    print(f"New API calls      : {summary['new_calls']}")
    print(f"Validation failures: {summary['validation_failure_count']}")
    print(f"Failed records     : {len(summary['failed_records'])}")
    if summary["failed_records"]:
        for fail in summary["failed_records"]:
            print(f"  - {fail['id']}: {fail['error']}")
    print(f"Output saved to : {summary['output_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
