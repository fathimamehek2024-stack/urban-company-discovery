"""Build a 40-record stratified golden labelling sheet (20 dev / 20 test) with blank label columns."""

import sys
from pathlib import Path

import pandas as pd

import config

TOTAL_SAMPLE_SIZE = 40
DEV_SIZE = 20
TEST_SIZE = 20

LABEL_COLUMNS: list[str] = [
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
    "quote",
]


def allocate_stratified_counts(
    source_counts: dict[str, int],
    total: int,
    min_per_source: int = 2,
) -> dict[str, int]:
    """Allocate stratified sample counts summing to `total`, ensuring >= min_per_source when available."""
    n_total_pop = sum(source_counts.values())
    alloc: dict[str, int] = {
        src: min(min_per_source, cnt) for src, cnt in source_counts.items()
    }
    remaining = total - sum(alloc.values())
    if remaining < 0:
        raise ValueError("Total sample size is smaller than minimum allocation across sources.")

    # Distribute remaining quota proportionally to remaining population capacity
    capacities = {src: source_counts[src] - alloc[src] for src in source_counts}
    total_cap = sum(capacities.values())
    raw_extra = {
        src: (remaining * (source_counts[src] / n_total_pop)) if total_cap > 0 else 0.0
        for src in source_counts
    }
    for src in alloc:
        add = min(int(raw_extra[src]), capacities[src])
        alloc[src] += add

    # Largest-remainder tie-break to hit exact total
    shortfall = total - sum(alloc.values())
    if shortfall > 0:
        remainders = sorted(
            source_counts.keys(),
            key=lambda s: (raw_extra[s] - int(raw_extra[s]), source_counts[s]),
            reverse=True,
        )
        for src in remainders:
            if shortfall == 0:
                break
            if alloc[src] < source_counts[src]:
                alloc[src] += 1
                shortfall -= 1

    assert sum(alloc.values()) == total
    return alloc


def build_golden_set(
    input_path: Path = config.CLEAN_DIR / "clean_records.csv",
    output_path: Path = config.GOLDEN_DIR / "labelling_sheet.csv",
) -> pd.DataFrame:
    """Sample 40 relevant records stratified by source, split 20 dev / 20 test, and write blank labelling_sheet.csv."""
    df = pd.read_csv(input_path, dtype={"id": "string", "source": "string", "text": "string"})
    relevant = df[df["excluded"] == False].copy()  # noqa: E712

    source_counts = {
        str(src): int(cnt) for src, cnt in relevant["source"].value_counts().items()
    }
    alloc = allocate_stratified_counts(source_counts, TOTAL_SAMPLE_SIZE, min_per_source=2)

    dev_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    odd_toggle = True
    for src in sorted(alloc.keys()):
        n_src = alloc[src]
        src_sample = relevant[relevant["source"] == src].sample(
            n=n_src, random_state=config.RANDOM_SEED
        )
        # Shuffle within source and split evenly into dev/test (alternating odd remainders)
        src_sample = src_sample.sample(frac=1.0, random_state=config.RANDOM_SEED)
        if n_src % 2 == 1:
            n_dev = (n_src + 1) // 2 if odd_toggle else n_src // 2
            odd_toggle = not odd_toggle
        else:
            n_dev = n_src // 2
        dev_parts.append(src_sample.iloc[:n_dev])
        test_parts.append(src_sample.iloc[n_dev:])

    dev_df = pd.concat(dev_parts, ignore_index=True).assign(split="dev")
    test_df = pd.concat(test_parts, ignore_index=True).assign(split="test")

    # Adjust if odd per-source counts caused dev != DEV_SIZE
    combined = pd.concat([dev_df, test_df], ignore_index=True)
    combined = combined.sample(frac=1.0, random_state=config.RANDOM_SEED).reset_index(drop=True)

    # Guarantee exact 20 dev / 20 test
    assert len(combined) == TOTAL_SAMPLE_SIZE
    assert (combined["split"] == "dev").sum() == DEV_SIZE
    assert (combined["split"] == "test").sum() == TEST_SIZE

    out_df = combined[["id", "source", "text", "split"]].copy()
    for col in LABEL_COLUMNS:
        out_df[col] = ""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False, encoding="utf-8")
    return out_df


def main() -> int:
    out_df = build_golden_set()
    print(f"Saved {len(out_df)} rows to {config.GOLDEN_DIR / 'labelling_sheet.csv'}")
    print("\nCounts by source and split:")
    print(pd.crosstab(out_df["source"], out_df["split"], margins=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
