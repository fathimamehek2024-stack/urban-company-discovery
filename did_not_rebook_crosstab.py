"""Cross-tabulate did_not_rebook and zero-theme records by booking_quality."""

from pathlib import Path

import pandas as pd

from bias_handling import _dist_with_pct, _parse_theme_ids
import config
import extract


def run_crosstab(
    extractions_path: Path = config.EXTRACTIONS_DIR / "extractions.csv",
) -> None:
    """Print did_not_rebook x booking_quality, fine examples, and zero-theme breakdown."""
    df = pd.read_csv(extractions_path, dtype=str, keep_default_na=False)
    rel = df[df["relevant"].str.strip() == "yes"].copy()
    bq_keys = extract.ALLOWED_BOOKING_QUALITY

    # 1 & 2. Filter to rebook_status == "did_not_rebook" and break down by booking_quality
    dnr = rel[rel["rebook_status"].str.strip() == "did_not_rebook"].copy()
    dnr_total = len(dnr)
    dnr_dist = _dist_with_pct(dnr["booking_quality"], bq_keys)

    print(f"=== 1. did_not_rebook x booking_quality (n={dnr_total} of {len(rel)} relevant) ===")
    for bq, stats in dnr_dist.items():
        print(f"  {bq:<15}: {stats['count']:>4}  ({stats['pct']:>5.2f}%)")

    # 3. Print up to 10 example quotes from the "fine" subset of did_not_rebook
    dnr_fine = dnr[dnr["booking_quality"].str.strip() == "fine"]
    print(f"\n=== 2. Example Quotes from did_not_rebook & booking_quality=='fine' (n={len(dnr_fine)}) ===")
    if dnr_fine.empty:
        print("  (none)")
    else:
        for idx, row in enumerate(dnr_fine.head(10).itertuples(index=False), start=1):
            print(f"  {idx:>2}. id={row.id} | source={row.source} | category={row.category}")
            print(f"      reason_stated={row.reason_stated!r}")
            print(f"      quote={row.quote!r}")

    # 4. Zero-theme records broken down by booking_quality
    rel["theme_count"] = rel["theme_ids"].apply(lambda x: len(_parse_theme_ids(x)))
    zero_theme = rel[rel["theme_count"] == 0]
    zt_total = len(zero_theme)
    zt_dist = _dist_with_pct(zero_theme["booking_quality"], bq_keys)

    print(f"\n=== 3. Zero-Theme Records x booking_quality (n={zt_total} of {len(rel)} relevant) ===")
    for bq, stats in zt_dist.items():
        print(f"  {bq:<15}: {stats['count']:>4}  ({stats['pct']:>5.2f}%)")


if __name__ == "__main__":
    run_crosstab()
