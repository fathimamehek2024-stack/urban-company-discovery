"""Analyze selection bias, diversion lower bound, and theme x booking_quality in extractions.csv."""

from collections import Counter
import json
from pathlib import Path
import re

import pandas as pd

import config
import extract

DIVERSION_PROXY_PATTERN = re.compile(
    r"\b(?:"
    r"local[_\s-]*(?:provider|vendor|technician|plumber|electrician|mechanic|service)|"
    r"private[_\s-]*technician|"
    r"offline(?:[_\s-]*service)?|"
    r"neighbou?r|family(?:[_\s-]*or[_\s-]*neighbou?r)?|relative|friend|"
    r"whatsapp|community(?:[_\s-]*group)?|society|rwa|"
    r"diy|myself|self"
    r")\b",
    flags=re.IGNORECASE,
)


def _is_diversion_proxy(who_turned_to: str) -> bool:
    """Return True if who_turned_to indicates diversion to local/family/WhatsApp/DIY."""
    val = who_turned_to.strip()
    if not val or val.lower() in {"not_stated", "unknown", "none"}:
        return False
    return bool(DIVERSION_PROXY_PATTERN.search(val))


def _parse_theme_ids(raw_val: str) -> list[str]:
    """Parse serialized JSON list of theme_ids safely."""
    text = raw_val.strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return []
    if isinstance(parsed, list):
        return [str(x).strip() for x in parsed if str(x).strip()]
    return []


def _dist_with_pct(series: pd.Series, ordered_keys: tuple[str, ...]) -> dict[str, dict]:
    """Build {value: {'count': int, 'pct': float}} for a categorical series."""
    total = len(series)
    counts = series.value_counts().to_dict()
    keys = list(ordered_keys) + [k for k in sorted(counts) if k not in ordered_keys]
    out: dict[str, dict] = {}
    for key in keys:
        cnt = int(counts.get(key, 0))
        out[key] = {
            "count": cnt,
            "pct": round(cnt / total * 100, 2) if total else 0.0,
        }
    return out


def build_bias_report(
    extractions_path: Path = config.EXTRACTIONS_DIR / "extractions.csv",
    codebook_path: Path = config.GOLDEN_DIR / "codebook.json",
    output_path: Path = config.EVALS_DIR / "bias_report.json",
) -> dict:
    """Compute bias, diversion lower bound, rebook rarity, and theme x booking_quality."""
    df = pd.read_csv(extractions_path, dtype=str, keep_default_na=False)
    rel = df[df["relevant"].str.strip() == "yes"].copy()
    total_relevant = len(rel)

    bq_keys = extract.ALLOWED_BOOKING_QUALITY
    rb_keys = extract.ALLOWED_REBOOK_STATUS

    # 1. booking_quality distribution overall and per source
    bq_overall = _dist_with_pct(rel["booking_quality"], bq_keys)
    bq_by_source: dict[str, dict] = {}
    for src, grp in rel.groupby("source", sort=True):
        bq_by_source[str(src)] = {
            "total": len(grp),
            "distribution": _dist_with_pct(grp["booking_quality"], bq_keys),
        }

    # 2. Diversion proxy count (explicitly labeled LOWER BOUND, never a rate)
    diversion_mask = rel["who_turned_to"].apply(_is_diversion_proxy)
    diversion_df = rel[diversion_mask]
    diversion_count = int(len(diversion_df))
    diversion_pct = round(diversion_count / total_relevant * 100, 2) if total_relevant else 0.0
    diversion_breakdown = diversion_df["who_turned_to"].value_counts().to_dict()

    diversion_proxy = {
        "label": "LOWER BOUND (never a true diversion rate — under-reported in public reviews)",
        "raw_count": diversion_count,
        "total_relevant": total_relevant,
        "pct_of_relevant_lower_bound": diversion_pct,
        "matched_who_turned_to_counts": {str(k): int(v) for k, v in diversion_breakdown.items()},
    }

    # 3. rebook_status distribution overall and per source
    rb_overall = _dist_with_pct(rel["rebook_status"], rb_keys)
    rb_by_source: dict[str, dict] = {}
    for src, grp in rel.groupby("source", sort=True):
        rb_by_source[str(src)] = {
            "total": len(grp),
            "distribution": _dist_with_pct(grp["rebook_status"], rb_keys),
        }

    # 4. Cross-tabulate booking_quality x theme_ids for all 9 codebook themes
    codebook = extract.load_codebook(codebook_path)
    theme_meta = {t["theme_id"]: t for t in codebook}
    theme_bq_counts: dict[str, Counter[str]] = {tid: Counter() for tid in theme_meta}

    zero_theme_count = 0
    has_theme_count = 0

    for row in rel[["booking_quality", "theme_ids"]].itertuples(index=False):
        tids = _parse_theme_ids(row.theme_ids)
        if not tids:
            zero_theme_count += 1
        else:
            has_theme_count += 1
        for tid in set(tids):
            if tid in theme_bq_counts:
                theme_bq_counts[tid][row.booking_quality] += 1

    theme_x_booking_quality: dict[str, dict] = {}
    for tid, meta in theme_meta.items():
        cnts = theme_bq_counts[tid]
        t_total = sum(cnts.values())
        dist: dict[str, dict] = {}
        for bq in bq_keys:
            c = int(cnts.get(bq, 0))
            dist[bq] = {
                "count": c,
                "pct": round(c / t_total * 100, 2) if t_total else 0.0,
            }
        theme_x_booking_quality[tid] = {
            "theme_name": meta["theme_name"],
            "metric_tree_node": meta["metric_tree_node"],
            "total_tagged": t_total,
            "by_booking_quality": dist,
        }

    # 5. Zero theme_ids vs >=1 theme_ids
    theme_coverage = {
        "zero_themes_count": zero_theme_count,
        "zero_themes_pct": round(zero_theme_count / total_relevant * 100, 2) if total_relevant else 0.0,
        "at_least_one_theme_count": has_theme_count,
        "at_least_one_theme_pct": round(has_theme_count / total_relevant * 100, 2) if total_relevant else 0.0,
    }

    report = {
        "extractions_path": str(extractions_path),
        "total_records": len(df),
        "total_relevant_yes": total_relevant,
        "booking_quality_overall": bq_overall,
        "booking_quality_by_source": bq_by_source,
        "diversion_signal_proxy": diversion_proxy,
        "rebook_status_overall": rb_overall,
        "rebook_status_by_source": rb_by_source,
        "theme_x_booking_quality": theme_x_booking_quality,
        "theme_coverage": theme_coverage,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Readable summary printout
    print(f"=== Bias & Core-Question Report ({total_relevant} relevant='yes' of {len(df)} rows) ===\n")

    print("1. booking_quality Distribution Per Source")
    print(
        "   Overall: "
        + " | ".join(f"{k}={bq_overall[k]['count']} ({bq_overall[k]['pct']}%)" for k in bq_keys)
    )
    for src, info in bq_by_source.items():
        d = info["distribution"]
        parts = " | ".join(f"{k}={d[k]['count']} ({d[k]['pct']}%)" for k in bq_keys)
        print(f"   - {src:<16} (n={info['total']:>4}): {parts}")

    print("\n2. Diversion Signal Proxy [LOWER BOUND — NOT A RATE]")
    print(
        f"   LOWER BOUND count: {diversion_count} / {total_relevant} "
        f"({diversion_pct}% of relevant records)"
    )
    print(f"   Matched who_turned_to values: {diversion_proxy['matched_who_turned_to_counts']}")

    print("\n3. rebook_status Distribution (Overall & Per Source)")
    print(
        "   Overall: "
        + " | ".join(f"{k}={rb_overall[k]['count']} ({rb_overall[k]['pct']}%)" for k in rb_keys)
    )
    for src, info in rb_by_source.items():
        d = info["distribution"]
        parts = " | ".join(f"{k}={d[k]['count']} ({d[k]['pct']}%)" for k in rb_keys)
        print(f"   - {src:<16} (n={info['total']:>4}): {parts}")

    print("\n4. booking_quality x theme_ids (Do problems happen even on 'fine' bookings?)")
    for tid, info in theme_x_booking_quality.items():
        d = info["by_booking_quality"]
        print(
            f"   - {tid:<30} [{info['metric_tree_node']}] (n={info['total_tagged']:>4}): "
            f"fine={d['fine']['count']:>3} ({d['fine']['pct']:>5.1f}%) | "
            f"problem={d['problem']['count']:>4} ({d['problem']['pct']:>5.1f}%) | "
            f"unclear={d['unclear']['count']:>3} ({d['unclear']['pct']:>5.1f}%) | "
            f"out_of_metric={d['out_of_metric']['count']:>2}"
        )

    print("\n5. Theme Assignment Coverage (Relevant Records)")
    print(
        f"   ZERO theme_ids assigned       : {zero_theme_count:>4} / {total_relevant} "
        f"({theme_coverage['zero_themes_pct']}%)"
    )
    print(
        f"   At least 1 theme_id assigned  : {has_theme_count:>4} / {total_relevant} "
        f"({theme_coverage['at_least_one_theme_pct']}%)"
    )
    print(f"\nSaved report to {output_path}")

    return report


if __name__ == "__main__":
    build_bias_report()
