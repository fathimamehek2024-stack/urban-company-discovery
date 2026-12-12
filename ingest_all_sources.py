"""
ingest_all_sources.py

Unifies four raw source files into a single raw_records table matching the
AI Discovery Engine Architecture v1 data model:

raw_records(id, source, date, language, url, text, dataset_version, rating)

Sources:
  1. urban_company_appstore_reviews.csv       -> source = "app_store"
  2. Urban_Company_Google_Play_5000.csv       -> source = "play_store"   (capped)
  3. Urban_Company_Reddit_Curated.csv         -> source = "reddit"       (tags stripped)
  4. Urban_Third_party_customer_review_tagged_1.csv -> source = "kaggle_reviews" (tags stripped)

Outputs:
  - data/raw/raw_records.csv
  - data/raw/unverified_reference_tags.csv   (Reddit + Kaggle pre-existing tags,
    provenance unknown, NOT used in extraction, scoring, or the golden set)
"""

import pandas as pd
import numpy as np

RAW_DIR = "data/raw"
DATASET_VERSION = "v1.0.0"
MAX_RECORDS_PER_SOURCE = 2000
RANDOM_SEED = 42

records = []
unverified_rows = []
summary = []


def safe_text(*parts):
    parts = [str(p).strip() for p in parts if pd.notna(p) and str(p).strip() not in ("", "nan")]
    return ". ".join(parts)


# ---------- 1. App Store ----------
a = pd.read_csv(f"{RAW_DIR}/urban_company_appstore_reviews.csv")
a_before = len(a)
a["date_parsed"] = pd.to_datetime(a["date"], errors="coerce", utc=True)
for _, row in a.iterrows():
    records.append({
        "id": f"app_store_{row['review_id']}",
        "source": "app_store",
        "date": row["date_parsed"].date().isoformat() if pd.notna(row["date_parsed"]) else "not_stated",
        "language": "not_stated",
        "url": "not_available",
        "text": safe_text(row.get("review_title"), row.get("review_text")),
        "dataset_version": DATASET_VERSION,
        "rating": row.get("rating", "not_stated"),
    })
summary.append(("app_store", a_before, len(a), a["date_parsed"].min(), a["date_parsed"].max(),
                 a["date_parsed"].isna().mean() * 100))

# ---------- 2. Google Play (capped) ----------
g = pd.read_csv(f"{RAW_DIR}/Urban_Company_Google_Play_5000.csv")
g_before = len(g)
g["date_parsed"] = pd.to_datetime(g["date"], errors="coerce")
dropped = 0
if len(g) > MAX_RECORDS_PER_SOURCE:
    g = g.sample(n=MAX_RECORDS_PER_SOURCE, random_state=RANDOM_SEED)
    dropped = g_before - MAX_RECORDS_PER_SOURCE
for _, row in g.iterrows():
    records.append({
        "id": f"play_store_{row['review_id']}",
        "source": "play_store",
        "date": row["date_parsed"].date().isoformat() if pd.notna(row["date_parsed"]) else "not_stated",
        "language": "not_stated",
        "url": "not_available",
        "text": safe_text(row.get("review_text")),
        "dataset_version": DATASET_VERSION,
        "rating": row.get("rating", "not_stated"),
    })
summary.append(("play_store", g_before, len(g), g["date_parsed"].min(), g["date_parsed"].max(),
                 g["date_parsed"].isna().mean() * 100))

# ---------- 3. Reddit (tags stripped) ----------
r = pd.read_csv(f"{RAW_DIR}/Urban_Company_Reddit_Curated.csv")
r_before = len(r)
r["date_parsed"] = pd.to_datetime(r["date"], errors="coerce")
unverified_cols_reddit = ["service_category", "sentiment", "theme_tags",
                           "repeat_use_signal", "non_return_intent", "provider_switch_signal"]
for _, row in r.iterrows():
    records.append({
        "id": f"reddit_{row['record_id']}",
        "source": "reddit",
        "date": row["date_parsed"].date().isoformat() if pd.notna(row["date_parsed"]) else "not_stated",
        "language": "not_stated",
        "url": row.get("source_url", "not_available"),
        "text": safe_text(row.get("thread_title_context"), row.get("review_text")),
        "dataset_version": DATASET_VERSION,
        "rating": "not_applicable",
    })
    unverified_rows.append({
        "id": f"reddit_{row['record_id']}",
        "source_of_tags": "reddit_curated_file",
        **{c: row.get(c) for c in unverified_cols_reddit},
    })
summary.append(("reddit", r_before, len(r), r["date_parsed"].min(), r["date_parsed"].max(),
                 r["date_parsed"].isna().mean() * 100))

# ---------- 4. Kaggle third-party (tags stripped) ----------
k = pd.read_csv(f"{RAW_DIR}/Urban_Third_party_customer_review_tagged_1.csv")
k_before = len(k)
k["date_parsed"] = pd.to_datetime(k["Date"], errors="coerce")
unverified_cols_kaggle = ["service_category", "sentiment_by_rating", "theme_tags",
                           "stated_nonreturn_intent", "explicit_repeat_experience",
                           "repeat_within_90_days",
                           "Booking / cancellation / rescheduling", "Professional behaviour / skill",
                           "Pricing / overcharging / value", "Poor service quality / incomplete work",
                           "Customer support / complaint resolution", "Late arrival / punctuality / no-show",
                           "Refund / warranty / guarantee", "Safety / trust / threat",
                           "Repeat-use / multiple experiences", "Local alternative / switched provider",
                           "Positive satisfaction / recommendation"]
for _, row in k.iterrows():
    records.append({
        "id": f"kaggle_{row['review_id']}",
        "source": "kaggle_reviews",
        "date": row["date_parsed"].date().isoformat() if pd.notna(row["date_parsed"]) else "not_stated",
        "language": "not_stated",
        "url": row.get("source_url", "not_available"),
        "text": safe_text(row.get("Review_Title_redacted"), row.get("Review_comment_redacted")),
        "dataset_version": DATASET_VERSION,
        "rating": row.get("Ratings_num", "not_stated"),
    })
    unverified_rows.append({
        "id": f"kaggle_{row['review_id']}",
        "source_of_tags": "kaggle_tagged_file",
        **{c: row.get(c) for c in unverified_cols_kaggle},
    })
summary.append(("kaggle_reviews", k_before, len(k), k["date_parsed"].min(), k["date_parsed"].max(),
                 k["date_parsed"].isna().mean() * 100))

# ---------- Write outputs ----------
raw_records = pd.DataFrame(records)
raw_records.to_csv(f"{RAW_DIR}/raw_records.csv", index=False)

unverified_df = pd.DataFrame(unverified_rows)
with open(f"{RAW_DIR}/unverified_reference_tags.csv", "w") as f:
    f.write("# Provenance unknown. Not hand-labeled by project owner.\n")
    f.write("# Not used in extraction, scoring, or the golden set. Reference only.\n")
unverified_df.to_csv(f"{RAW_DIR}/unverified_reference_tags.csv", mode="a", index=False)

# ---------- Print summary ----------
print("=" * 70)
print("INGESTION SUMMARY")
print("=" * 70)
print(f"{'Source':<16}{'Before':>8}{'After':>8}{'Date min':>14}{'Date max':>14}{'% missing date':>16}")
for name, before, after, dmin, dmax, pct_missing in summary:
    dmin_s = str(dmin.date()) if pd.notna(dmin) else "n/a"
    dmax_s = str(dmax.date()) if pd.notna(dmax) else "n/a"
    print(f"{name:<16}{before:>8}{after:>8}{dmin_s:>14}{dmax_s:>14}{pct_missing:>15.1f}%")

print("-" * 70)
print(f"Google Play rows dropped by MAX_RECORDS_PER_SOURCE cap ({MAX_RECORDS_PER_SOURCE}): {dropped}")
print(f"TOTAL raw_records rows: {len(raw_records)}")
print(f"Unverified reference tag rows (Reddit + Kaggle, not used downstream): {len(unverified_df)}")
print("=" * 70)
print(f"Output written to: {RAW_DIR}/raw_records.csv")
print(f"Output written to: {RAW_DIR}/unverified_reference_tags.csv")
