"""Normalize explicit free-text category labels in data/golden/labelling_sheet.csv."""

from pathlib import Path

import pandas as pd

import config

ALLOWED_CATEGORIES: set[str] = set(config.CATEGORIES) | {"not_stated"}

EXPLICIT_CATEGORY_MAP: dict[str, str] = {
    "not stated": "not_stated",
    "Deep home cleaning": "deep cleaning",
    "Bathroom cleaning": "deep cleaning",
    "Cleaning": "deep cleaning",
    "House cleaning": "deep cleaning",
    "Plumbing / water tank installation": "plumbing",
    "AC repair / servicing": "AC servicing",
    "AC service": "AC servicing",
    "Beauty services": "salon and beauty",
    "Salon / beauty service": "salon and beauty",
    "Salon / haircut": "salon and beauty",
    "Salon services": "salon and beauty",
    "Appliance repair / refrigerator cleaning": "other",
    "Car cleaning / detailing": "other",
    "House painting": "other",
    "Wall panel service": "other",
    "Water purifier product order": "other",
}

EXCLUDED_CATEGORIES: set[str] = {"InstaHelp"}


def normalize_golden_categories(
    golden_path: Path = config.GOLDEN_DIR / "labelling_sheet.csv",
    excluded_path: Path = config.GOLDEN_DIR / "instahelp_excluded.csv",
) -> None:
    """Map category values to canonical schema, move InstaHelp aside, and print diff."""
    df = pd.read_csv(golden_path, dtype=str, keep_default_na=False)

    # Move InstaHelp records aside so they aren't forced into a category or scored
    excluded_mask = df["category"].str.strip().isin(EXCLUDED_CATEGORIES)
    if excluded_mask.any():
        excluded_df = df[excluded_mask].copy()
        excluded_df.to_csv(excluded_path, index=False, encoding="utf-8")
        print(f"Moved {len(excluded_df)} InstaHelp record(s) aside to {excluded_path}:")
        for r in excluded_df.itertuples(index=False):
            print(f"  - {r.id} (split={r.split}, category={r.category!r})")
        print()
        df = df[~excluded_mask].copy()

    old_series = df["category"].copy()

    unmapped_counts: dict[str, int] = {}
    changes: list[tuple[str, str, str]] = []
    new_values: list[str] = []

    for row_id, raw_val in zip(df["id"], old_series):
        val = raw_val.strip()
        if val in EXPLICIT_CATEGORY_MAP:
            mapped = EXPLICIT_CATEGORY_MAP[val]
        elif val in ALLOWED_CATEGORIES:
            mapped = val
        else:
            mapped = raw_val
            unmapped_counts[raw_val] = unmapped_counts.get(raw_val, 0) + 1

        new_values.append(mapped)
        if mapped != raw_val:
            changes.append((row_id, raw_val, mapped))

    print(f"Loaded {len(df)} rows from {golden_path}\n")

    print("=== Before / After Diff ===")
    if not changes:
        print("  (no rows changed)")
    else:
        for row_id, old_val, new_val in changes:
            print(f"  - {row_id}: {old_val!r} -> {new_val!r}")
    print(f"Total rows updated: {len(changes)}")

    print("\n=== Unmapped Non-Canonical Category Values (left untouched) ===")
    if not unmapped_counts:
        print("  (none)")
    else:
        for val, cnt in sorted(unmapped_counts.items(), key=lambda x: (-x[1], x[0])):
            print(f"  - {val!r}: {cnt}")

    df["category"] = new_values
    df.to_csv(golden_path, index=False, encoding="utf-8")
    print(f"\nSaved updated category column to {golden_path}")


if __name__ == "__main__":
    normalize_golden_categories()
