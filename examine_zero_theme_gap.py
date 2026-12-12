"""Inspect random sample of zero-theme records where booking_quality is problem or unclear."""

from pathlib import Path

import pandas as pd

from bias_handling import _parse_theme_ids
import config


def inspect_zero_theme_gap(
    extractions_path: Path = config.EXTRACTIONS_DIR / "extractions.csv",
    sample_size: int = 15,
    seed: int = config.RANDOM_SEED,
) -> None:
    """Filter relevant='yes', empty theme_ids, booking_quality in (problem, unclear) and sample quotes."""
    df = pd.read_csv(extractions_path, dtype=str, keep_default_na=False)
    rel = df[df["relevant"].str.strip() == "yes"].copy()
    rel["theme_count"] = rel["theme_ids"].apply(lambda x: len(_parse_theme_ids(x)))

    gap_df = rel[
        (rel["theme_count"] == 0)
        & (rel["booking_quality"].str.strip().isin(["problem", "unclear"]))
    ]
    n_total = len(gap_df)
    n_sample = min(sample_size, n_total)
    sampled = gap_df.sample(n=n_sample, random_state=seed)

    print(
        f"Zero-theme gap group (relevant='yes', theme_ids=[], booking_quality in ('problem','unclear')): "
        f"{n_total} records"
    )
    print(f"Random sample (n={n_sample}, seed={seed}):\n")

    for idx, row in enumerate(sampled.itertuples(index=False), start=1):
        print(f"{idx:>2}. id={row.id} | source={row.source} | booking_quality={row.booking_quality}")
        print(f"    reason_stated: {row.reason_stated!r}")
        print(f"    quote        : {row.quote!r}")


if __name__ == "__main__":
    inspect_zero_theme_gap()
