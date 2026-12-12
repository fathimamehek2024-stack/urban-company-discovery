"""Compute theme frequency, booking_quality, and rebook_status per category (n >= 15)."""

import json
from pathlib import Path

import pandas as pd

from bias_handling import _dist_with_pct, _parse_theme_ids
import config
import extract

MIN_CATEGORY_N = 15
MIN_REBOOK_N = 15


def build_theme_by_category(
    extractions_path: Path = config.EXTRACTIONS_DIR / "extractions.csv",
    codebook_path: Path = config.GOLDEN_DIR / "codebook.json",
    output_path: Path = config.OPPORTUNITIES_DIR / "theme_by_category.json",
) -> dict:
    """Compute per-category theme shares, booking_quality, and rebook_status."""
    df = pd.read_csv(extractions_path, dtype=str, keep_default_na=False)
    rel = df[df["relevant"].str.strip() == "yes"].copy()
    total_relevant = len(rel)
    rel["theme_list"] = rel["theme_ids"].apply(_parse_theme_ids)

    codebook = extract.load_codebook(codebook_path)
    theme_ids = [t["theme_id"] for t in codebook]
    theme_names = {t["theme_id"]: t["theme_name"] for t in codebook}

    cat_counts_all = rel["category"].str.strip().value_counts().to_dict()
    category_distribution = [
        {
            "category": str(cat),
            "count": int(cnt),
            "pct": round(int(cnt) / total_relevant * 100, 2) if total_relevant else 0.0,
        }
        for cat, cnt in cat_counts_all.items()
    ]

    categories_out: list[dict] = []
    for cat, cnt in cat_counts_all.items():
        if cat == "not_stated" or int(cnt) < MIN_CATEGORY_N:
            continue
        sub = rel[rel["category"].str.strip() == cat]
        n_cat = int(len(sub))

        # 1. % tagged with each of the 9 codebook themes
        theme_shares: dict[str, dict] = {}
        for tid in theme_ids:
            t_cnt = int(sub["theme_list"].apply(lambda lst, target=tid: target in lst).sum())
            theme_shares[tid] = {
                "theme_name": theme_names[tid],
                "count": t_cnt,
                "pct": round(t_cnt / n_cat * 100, 2) if n_cat else 0.0,
            }

        top_themes = sorted(
            [
                {"theme_id": tid, **vals}
                for tid, vals in theme_shares.items()
                if vals["count"] > 0
            ],
            key=lambda x: (-x["count"], -x["pct"]),
        )

        # 2. booking_quality breakdown
        bq_dist = _dist_with_pct(sub["booking_quality"].str.strip(), extract.ALLOWED_BOOKING_QUALITY)

        # 3. rebook_status where rebook_status != "unknown"
        known = sub[sub["rebook_status"].str.strip().isin(["rebooked", "did_not_rebook"])]
        known_n = int(len(known))
        dnr_k = int((known["rebook_status"].str.strip() == "did_not_rebook").sum())
        reb_k = int((known["rebook_status"].str.strip() == "rebooked").sum())

        categories_out.append(
            {
                "category": str(cat),
                "count": n_cat,
                "share_of_relevant_pct": round(n_cat / total_relevant * 100, 2) if total_relevant else 0.0,
                "booking_quality": bq_dist,
                "rebook_status_known": {
                    "known_n": known_n,
                    "did_not_rebook": dnr_k,
                    "rebooked": reb_k,
                    "pct_did_not_rebook": round(dnr_k / known_n * 100, 1) if known_n else 0.0,
                    "reliable": known_n >= MIN_REBOOK_N,
                },
                "theme_shares": theme_shares,
                "top_themes": top_themes,
            }
        )

    result = {
        "extractions_path": str(extractions_path),
        "total_relevant_records": total_relevant,
        "min_category_n": MIN_CATEGORY_N,
        "category_distribution": category_distribution,
        "categories": categories_out,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Saved {output_path} ({len(categories_out)} categories with n >= {MIN_CATEGORY_N} "
        f"out of {total_relevant} relevant records)"
    )
    for c in categories_out:
        top_t = c["top_themes"][0]["theme_id"] if c["top_themes"] else "none"
        rb = c["rebook_status_known"]
        print(
            f"  - {c['category']:<18} n={c['count']:>3} | "
            f"problem={c['booking_quality']['problem']['pct']:>5.1f}% | "
            f"fine={c['booking_quality']['fine']['pct']:>5.1f}% | "
            f"rebook_known_n={rb['known_n']:>2} | top_theme={top_t}"
        )
    return result


if __name__ == "__main__":
    build_theme_by_category()
