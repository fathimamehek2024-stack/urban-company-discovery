"""Clean raw_records.csv without deleting rows, tagging exclusions and writing funnel metrics."""

import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

import config

MIN_WORDS = 5

# Category-specific keyword expansions keyed by canonical config.CATEGORIES entries
CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "AC servicing": [
        "ac",
        "a/c",
        "air conditioner",
        "air conditioning",
        "cooling",
        "split ac",
        "window ac",
    ],
    "deep cleaning": [
        "deep cleaning",
        "deep clean",
        "cleaning",
        "clean",
        "bathroom",
        "kitchen",
        "sofa",
        "carpet",
        "housekeeping",
    ],
    "plumbing": [
        "plumbing",
        "plumber",
        "pipe",
        "tap",
        "leak",
        "leakage",
        "sink",
        "drain",
        "toilet",
        "geyser",
    ],
    "electrical": [
        "electrical",
        "electrician",
        "wiring",
        "switch",
        "fan",
        "mcb",
        "socket",
        "appliance",
        "repair",
    ],
    "salon and beauty": [
        "salon",
        "beauty",
        "haircut",
        "facial",
        "waxing",
        "pedicure",
        "manicure",
        "massage",
        "spa",
        "grooming",
        "makeup",
        "threading",
        "beard",
    ],
    "pest control": [
        "pest control",
        "pest",
        "cockroach",
        "termite",
        "bedbug",
        "bed bug",
        "mosquito",
        "rodent",
        "fumigation",
    ],
    "other": [
        "carpenter",
        "carpentry",
        "painter",
        "painting",
        "water purifier",
        "ro service",
        "washing machine",
        "refrigerator",
        "fridge",
        "microwave",
        "tv repair",
    ],
}

BRAND_AND_SERVICE_KEYWORDS: list[str] = [
    "urban company",
    "urbancompany",
    "urban clap",
    "urbanclap",
    "uc",
    "insta help",
    "instahelp",
    "booking",
    "book",
    "booked",
    "slot",
    "slots",
    "appointment",
    "reschedule",
    "service",
    "services",
    "servicing",
    "professional",
    "professionals",
    "technician",
    "technicians",
    "technition",
    "partner",
    "partners",
    "beautician",
    "therapist",
    "helper",
    "helpers",
    "worker",
    "workers",
    "maid",
    "expert",
    "experts",
    "staff",
    "refund",
    "membership",
    "contact",
    "support",
    "app",
    "experience",
    "charge",
    "charges",
    "price",
    "pricing",
    "visit",
    "visiting",
]

# Curated Urban-Company-specific sources default on-topic unless naming a different brand with no UC mention
CURATED_UC_SOURCES: set[str] = {"play_store", "app_store", "kaggle_reviews"}

# Explicit Urban Company brand references
UC_BRAND_PATTERN = re.compile(
    r"\b(?:urban\s*company|urban\s*clap|uc)\b",
    flags=re.IGNORECASE,
)

# Explicit non-Urban-Company / competitor brand names
NON_UC_BRAND_PATTERN = re.compile(
    r"\b(?:"
    + "|".join(
        re.escape(b)
        for b in [
            "urban vedic",
            "urbanvedic",
            "nobroker",
            "no broker",
            "housejoy",
            "justdial",
            "just dial",
            "befikr",
            "sulekha",
            "zimmber",
            "timesaverz",
            "taskrabbit",
            "mr right",
            "yes madam",
            "yesmadam",
            "snabbit",
            "pronto",
            "broomies",
            "bookmybai",
        ]
    )
    + r")\b",
    flags=re.IGNORECASE,
)

# Precompile on-topic keyword pattern using config.CATEGORIES
_all_keywords: list[str] = list(BRAND_AND_SERVICE_KEYWORDS)
for _cat in config.CATEGORIES:
    _all_keywords.extend(CATEGORY_KEYWORDS.get(_cat, [_cat.lower()]))
_ON_TOPIC_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(kw) for kw in sorted(set(_all_keywords), key=len, reverse=True)) + r")\b",
    flags=re.IGNORECASE,
)

# Spam patterns
_RATING_ONLY_PATTERN = re.compile(
    r"^\s*(?:\d+(?:\.\d+)?\s*(?:/\s*\d+|stars?|out of \d+)?|stars?|rating)\s*[!?.]*\s*$",
    flags=re.IGNORECASE,
)
_REPEATED_LETTER_PATTERN = re.compile(r"([^\W\d_])\1{5,}", flags=re.UNICODE)
_REPEATED_PUNCT_ONLY_PATTERN = re.compile(r"^[\W\d_]+$", flags=re.UNICODE)
_REPEATED_WORD_PATTERN = re.compile(r"\b([^\W\d_]{2,})(?:\s+\1){3,}\b", flags=re.IGNORECASE | re.UNICODE)


def light_clean_text(text: object) -> str:
    """Apply reversible light cleaning: Unicode NFKC normalization, control-char removal, whitespace collapse."""
    if pd.isna(text):
        return ""
    s = str(text)
    s = unicodedata.normalize("NFKC", s)
    # Remove zero-width / non-printable control characters
    s = re.sub(r"[\u200b-\u200f\u202a-\u202e\ufeff\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", s)
    # Collapse all whitespace runs (including newlines/tabs) to single spaces
    s = re.sub(r"\s+", " ", s).strip()
    return s


def is_spam(text: str) -> bool:
    """Return True if text is rating-only, repeated characters, or repeated words."""
    if not text:
        return True
    if _RATING_ONLY_PATTERN.match(text):
        return True
    if _REPEATED_PUNCT_ONLY_PATTERN.match(text):
        return True
    real_words = re.findall(r"[^\W\d_]{2,}", text, flags=re.UNICODE)
    if len(real_words) < 3:
        return True
    if _REPEATED_LETTER_PATTERN.search(text):
        return True
    if _REPEATED_WORD_PATTERN.search(text):
        return True
    if len({w.lower() for w in real_words}) <= 3:
        return True
    return False


def is_on_topic(text: str, source: str) -> bool:
    """Determine if a record is on-topic based on source and keyword/brand rules."""
    if source in CURATED_UC_SOURCES:
        return True
    if NON_UC_BRAND_PATTERN.search(text) and not UC_BRAND_PATTERN.search(text):
        return False
    return bool(_ON_TOPIC_PATTERN.search(text))


def clean_records(
    input_path: Path = config.RAW_DIR / "raw_records.csv",
    output_csv: Path = config.CLEAN_DIR / "clean_records.csv",
    output_funnel: Path = config.CLEAN_DIR / "funnel.json",
) -> tuple[pd.DataFrame, dict]:
    """Read raw_records.csv, tag exclusions without deleting rows, and write clean_records.csv + funnel.json."""
    df = pd.read_csv(input_path, dtype={"id": "string", "source": "string"})
    df["original_text"] = df["text"].astype("string")
    df["text"] = df["original_text"].map(light_clean_text).astype("string")

    n_rows = len(df)
    excluded = pd.Series(False, index=df.index, dtype="boolean")
    reason = pd.Series("none", index=df.index, dtype="string")

    # 1. duplicate: exact duplicate text after lowercasing and stripping whitespace (keep first)
    dedup_key = df["text"].str.lower().str.strip()
    is_dup = dedup_key.duplicated(keep="first")
    excluded = excluded | is_dup
    reason = reason.mask(is_dup, "duplicate")

    # 2. too_short: under 15 words after cleaning
    word_counts = df["text"].str.split().str.len().fillna(0)
    is_short = (~excluded) & (word_counts < MIN_WORDS)
    excluded = excluded | is_short
    reason = reason.mask(is_short, "too_short")

    # 3. spam: rating/stars with no real words, repeated chars, or repeated words
    is_spam_mask = (~excluded) & df["text"].map(is_spam)
    excluded = excluded | is_spam_mask
    reason = reason.mask(is_spam_mask, "spam")

    # 4. off_topic: play_store/app_store default on-topic unless naming a competitor/other brand;
    #    other sources (reddit, kaggle_reviews) require matching broadened on-topic keywords
    on_topic_mask = pd.Series(
        [is_on_topic(txt, str(src)) for txt, src in zip(df["text"], df["source"])],
        index=df.index,
        dtype="boolean",
    )
    is_off_topic = (~excluded) & (~on_topic_mask)
    excluded = excluded | is_off_topic
    reason = reason.mask(is_off_topic, "off_topic")

    # 5. Everything else remains excluded=False, exclusion_reason="none"
    df["excluded"] = excluded
    df["exclusion_reason"] = reason

    assert len(df) == n_rows, "Row count changed during cleaning; rows must never be deleted."

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8")

    # Build funnel metrics
    before_by_source = {str(k): int(v) for k, v in df["source"].value_counts().items()}
    after_df = df[~df["excluded"]]
    after_by_source = {
        str(src): int((after_df["source"] == src).sum()) for src in before_by_source
    }
    reason_order = ["duplicate", "too_short", "spam", "off_topic", "none"]
    by_reason = {r: int((df["exclusion_reason"] == r).sum()) for r in reason_order}

    funnel = {
        "dataset_version": config.DATASET_VERSION,
        "total_rows": int(n_rows),
        "total_excluded": int(df["excluded"].sum()),
        "total_relevant_for_extraction": int((~df["excluded"]).sum()),
        "by_exclusion_reason": by_reason,
        "by_source": {
            src: {
                "before": before_by_source[src],
                "after": after_by_source[src],
                "excluded": before_by_source[src] - after_by_source[src],
            }
            for src in before_by_source
        },
    }

    output_funnel.write_text(json.dumps(funnel, indent=2), encoding="utf-8")
    return df, funnel


def print_summary(funnel: dict) -> None:
    """Print a human-readable cleaning funnel summary."""
    print(f"Total rows: {funnel['total_rows']}")
    print(f"Total excluded: {funnel['total_excluded']}")
    print(f"Relevant for extraction: {funnel['total_relevant_for_extraction']}")
    print("\nExcluded by reason:")
    for reason, count in funnel["by_exclusion_reason"].items():
        if reason != "none":
            print(f"  {reason:<12} {count}")
    print("\nRemaining relevant for extraction per source (before -> after):")
    for src, stats in funnel["by_source"].items():
        print(f"  {src:<16} {stats['before']:>4} -> {stats['after']:>4} (excluded: {stats['excluded']})")


if __name__ == "__main__":
    clean_df, funnel_data = clean_records()
    print_summary(funnel_data)

    off_topic_df = clean_df[clean_df["exclusion_reason"] == "off_topic"]
    print(f"\nAll rows excluded as off_topic ({len(off_topic_df)}):")
    for idx, row in enumerate(off_topic_df.itertuples(index=False), start=1):
        print(f"  {idx:>2}. [{row.source}] ({row.id}) {row.text}")
