"""Retry failed records in data/extractions/extractions.csv using extract.py."""

import argparse
from pathlib import Path
import sys
import time

from openai import OpenAI
import pandas as pd

import config
import extract


def retry_failed_records(
    extractions_path: Path = config.EXTRACTIONS_DIR / "extractions.csv",
    clean_path: Path = config.CLEAN_DIR / "clean_records.csv",
    codebook_path: Path = config.GOLDEN_DIR / "codebook.json",
    delay_seconds: float = 1.5,
    limit: int | None = None,
) -> dict:
    """Re-run extraction for rows with non-empty error and update extractions.csv in place."""
    if not extractions_path.exists():
        raise FileNotFoundError(f"Extractions file not found: {extractions_path}")

    ext_df = pd.read_csv(extractions_path, dtype=str, keep_default_na=False)
    clean_df = pd.read_csv(clean_path, dtype=str, keep_default_na=False)
    text_by_id = dict(zip(clean_df["id"], clean_df["text"]))

    failed_indices = ext_df.index[ext_df["error"].str.strip() != ""].tolist()
    if limit is not None:
        failed_indices = failed_indices[:limit]

    attempted = len(failed_indices)
    if attempted == 0:
        print("0 attempted, 0 recovered, 0 still failed")
        return {"attempted": 0, "recovered": 0, "still_failed": 0, "failed_ids": []}

    api_key = config.get_llm_api_key()
    codebook = extract.load_codebook(codebook_path)
    valid_theme_ids = {t["theme_id"] for t in codebook}
    client = OpenAI(api_key=api_key, base_url=config.LLM_BASE_URL)

    recovered = 0
    still_failed_ids: list[str] = []

    for pos, row_idx in enumerate(failed_indices, start=1):
        rec_id = ext_df.at[row_idx, "id"]
        rec_source = ext_df.at[row_idx, "source"]
        rec_text = text_by_id.get(rec_id, "")

        if not rec_text:
            msg = "Record text not found in clean_records.csv"
            print(f"[STILL FAILED AFTER RETRY] {rec_id}: {msg}", flush=True)
            still_failed_ids.append(rec_id)
            continue

        try:
            extracted, val_failures, from_cache = extract.extract_single_record(
                client=client,
                record_id=rec_id,
                text=rec_text,
                codebook=codebook,
                valid_theme_ids=valid_theme_ids,
                prompt_version=config.PROMPT_VERSION,
                model=config.LLM_MODEL,
            )
            new_row = extract.build_extraction_row(
                rec_id=rec_id,
                rec_source=rec_source,
                rec_text=rec_text,
                extracted=extracted,
                val_failures=val_failures,
                prompt_version=config.PROMPT_VERSION,
                model=config.LLM_MODEL,
            )
            for col in ext_df.columns:
                if col in new_row:
                    val = new_row[col]
                    ext_df.at[row_idx, col] = "" if val is None else str(val)

            recovered += 1
            print(
                f"[{pos}/{attempted}] Recovered {rec_id} "
                f"(cache={from_cache}, quote_verified={new_row['quote_verified']})",
                flush=True,
            )
            if not from_cache and delay_seconds > 0 and pos < attempted:
                time.sleep(delay_seconds)

        except Exception as exc:
            still_failed_ids.append(rec_id)
            print(f"[STILL FAILED AFTER RETRY] {rec_id}: {exc}", flush=True)
            if delay_seconds > 0 and pos < attempted:
                time.sleep(delay_seconds)

    if recovered > 0:
        ext_df.to_csv(extractions_path, index=False, encoding="utf-8")

    still_failed = len(still_failed_ids)
    print(f"\nSummary: {attempted} attempted, {recovered} recovered, {still_failed} still failed")
    return {
        "attempted": attempted,
        "recovered": recovered,
        "still_failed": still_failed,
        "failed_ids": still_failed_ids,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retry failed records in extractions.csv")
    parser.add_argument(
        "--delay",
        type=float,
        default=1.5,
        help="Seconds to wait between API calls (default: 1.5)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of failed records to retry",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    retry_failed_records(delay_seconds=args.delay, limit=args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
