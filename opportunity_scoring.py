"""Compute opportunity scores per codebook theme from data/extractions/extractions.csv."""

import json
import math
from pathlib import Path

import pandas as pd

from bias_handling import _parse_theme_ids
import config

WILSON_Z_95 = 1.959963984540054
MIN_REBOOK_N = 15


def wilson_ci(k: int, n: int, z: float = WILSON_Z_95) -> tuple[float, float]:
    """Return (lower, upper) Wilson score 95% confidence interval for proportion k/n."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half_width = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return (max(0.0, center - half_width), min(1.0, center + half_width))


def score_opportunities(
    extractions_path: Path = config.EXTRACTIONS_DIR / "extractions.csv",
    codebook_path: Path = config.GOLDEN_DIR / "codebook.json",
    output_path: Path = config.OPPORTUNITIES_DIR / "opportunity_scores.json",
) -> dict:
    """Compute Frequency, Lift (with Wilson 95% CI), Severity, Stated-Reason Share, and Opportunity."""
    df = pd.read_csv(extractions_path, dtype=str, keep_default_na=False)
    rel = df[df["relevant"].str.strip() == "yes"].copy()
    total_relevant = len(rel)

    raw_cb = json.loads(codebook_path.read_text(encoding="utf-8"))
    cb_themes = raw_cb.get("themes", raw_cb) if isinstance(raw_cb, dict) else raw_cb

    rel["theme_list"] = rel["theme_ids"].apply(_parse_theme_ids)
    rel["rebook_known"] = rel["rebook_status"].str.strip().isin(["rebooked", "did_not_rebook"])
    rel["did_not_rebook_flag"] = rel["rebook_status"].str.strip() == "did_not_rebook"
    rel["has_reason"] = ~rel["reason_stated"].str.strip().isin(["", "not_stated", "unknown"])
    rel["sev_num"] = pd.to_numeric(rel["severity"], errors="coerce")

    # Baseline non-rebook rate among relevant records with known rebook_status
    base_known_df = rel[rel["rebook_known"]]
    base_n = len(base_known_df)
    base_k = int(base_known_df["did_not_rebook_flag"].sum())
    base_rate = (base_k / base_n) if base_n > 0 else 0.0
    total_with_reason = int(rel["has_reason"].sum())

    rows: list[dict] = []
    for t in cb_themes:
        tid = t["theme_id"]
        t_mask = rel["theme_list"].apply(lambda lst, target=tid: target in lst)
        t_df = rel[t_mask]
        count = int(len(t_df))
        frequency = (count / total_relevant) if total_relevant > 0 else 0.0

        # Lift + Wilson 95% CI
        t_known = t_df[t_df["rebook_known"]]
        n_known = int(len(t_known))
        k_dnr = int(t_known["did_not_rebook_flag"].sum())
        p_theme = (k_dnr / n_known) if n_known > 0 else 0.0
        p_low, p_high = wilson_ci(k_dnr, n_known)

        if base_rate > 0 and n_known > 0:
            lift = p_theme / base_rate
            lift_ci_low = p_low / base_rate
            lift_ci_high = p_high / base_rate
        else:
            lift = 0.0
            lift_ci_low = 0.0
            lift_ci_high = 0.0

        # Mean 1-3 severity
        sev_vals = t_df["sev_num"].dropna()
        severity_mean = float(sev_vals.mean()) if len(sev_vals) > 0 else 0.0

        # Stated-reason share
        reason_count = int(t_df["has_reason"].sum())
        stated_reason_share = (reason_count / total_with_reason) if total_with_reason > 0 else 0.0

        # Opportunity = Frequency * Lift * Severity (Fit never multiplied in)
        opportunity = frequency * lift * severity_mean

        reliability = (
            "reliable" if n_known >= MIN_REBOOK_N else "unreliable -- insufficient n"
        )

        rows.append(
            {
                "theme_id": tid,
                "theme_name": t.get("name") or t.get("theme_name", ""),
                "metric_tree_node": t.get("metric_tree_node", "unclear"),
                "count": count,
                "frequency": round(frequency, 6),
                "frequency_pct": round(frequency * 100, 2),
                "rebook_known_n": n_known,
                "did_not_rebook_k": k_dnr,
                "p_did_not_rebook": round(p_theme, 4),
                "lift": round(lift, 4),
                "lift_wilson_95_ci": [round(lift_ci_low, 4), round(lift_ci_high, 4)],
                "severity_mean": round(severity_mean, 4),
                "stated_reason_count": reason_count,
                "stated_reason_share": round(stated_reason_share, 6),
                "stated_reason_share_pct": round(stated_reason_share * 100, 2),
                "fit_score": t.get("fit_score"),
                "fit_reason": t.get("fit_reason", ""),
                "opportunity": round(opportunity, 6),
                "reliability": reliability,
            }
        )

    # Primary ranking by Opportunity = Frequency * Lift * Severity
    rows.sort(key=lambda r: r["opportunity"], reverse=True)
    for rank, r in enumerate(rows, start=1):
        r["rank_opportunity"] = rank

    # Equal-weights (1x1x1) sensitivity check on max-normalized (Frequency, Lift, Severity)
    max_freq = max((r["frequency"] for r in rows), default=1.0) or 1.0
    max_lift = max((r["lift"] for r in rows), default=1.0) or 1.0
    max_sev = max((r["severity_mean"] for r in rows), default=1.0) or 1.0
    for r in rows:
        eq_score = (
            (r["frequency"] / max_freq)
            + (r["lift"] / max_lift)
            + (r["severity_mean"] / max_sev)
        ) / 3.0
        r["equal_weight_1x1x1_score"] = round(eq_score, 4)

    eq_ranked = sorted(rows, key=lambda r: r["equal_weight_1x1x1_score"], reverse=True)
    for eq_rank, r in enumerate(eq_ranked, start=1):
        r["rank_equal_weight_1x1x1"] = eq_rank

    top2_primary = [r["theme_id"] for r in rows[:2]]
    top2_equal = [r["theme_id"] for r in eq_ranked[:2]]
    top2_changed = top2_primary != top2_equal

    result = {
        "extractions_path": str(extractions_path),
        "codebook_path": str(codebook_path),
        "total_relevant_records": total_relevant,
        "total_with_stated_reason": total_with_reason,
        "rebook_baseline": {
            "known_rebook_n": base_n,
            "did_not_rebook_k": base_k,
            "baseline_p_did_not_rebook": round(base_rate, 4),
        },
        "sensitivity_check": {
            "method": "equal_weights_1x1x1_normalized_mean(frequency, lift, severity_mean)",
            "top2_opportunity": top2_primary,
            "top2_equal_weights": top2_equal,
            "top2_changed": top2_changed,
        },
        "themes": rows,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print clean ranked table
    print(
        f"=== Opportunity Scoring ({total_relevant} relevant='yes' records | "
        f"baseline P(did_not_rebook|known)={base_k}/{base_n}={base_rate:.3f} | "
        f"stated_reason n={total_with_reason}) ===\n"
    )
    header = (
        f"{'Rk':>2}  {'Theme ID':<29} {'Cnt':>4} {'Freq%':>6} "
        f"{'Lift [95% Wilson CI] (n)':<28} {'Sev':>5} {'Rsn%':>6} "
        f"{'Fit':>3} {'Opp':>7}  Status"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        ci_lo, ci_hi = r["lift_wilson_95_ci"]
        lift_str = f"{r['lift']:.2f} [{ci_lo:.2f}, {ci_hi:.2f}] (n={r['rebook_known_n']})"
        line = (
            f"{r['rank_opportunity']:>2}  {r['theme_id']:<29} {r['count']:>4} "
            f"{r['frequency_pct']:>5.1f}% {lift_str:<28} {r['severity_mean']:>5.2f} "
            f"{r['stated_reason_share_pct']:>5.1f}% {str(r['fit_score']):>3} "
            f"{r['opportunity']:>7.4f}  {r['reliability']}"
        )
        if r["reliability"] != "reliable":
            # Grey out unreliable rows in ANSI terminals while keeping explicit status text
            print(f"\033[90m{line}\033[0m")
        else:
            print(line)

    print("\n=== Sensitivity Check: Equal Weights (1x1x1 Normalized) ===")
    print(f"{'EqRk':>4}  {'OppRk':>5}  {'Theme ID':<29} {'1x1x1':>7}  {'Opp':>7}  Status")
    print("-" * 78)
    for r in eq_ranked:
        line = (
            f"{r['rank_equal_weight_1x1x1']:>4}  {r['rank_opportunity']:>5}  "
            f"{r['theme_id']:<29} {r['equal_weight_1x1x1_score']:>7.4f}  "
            f"{r['opportunity']:>7.4f}  {r['reliability']}"
        )
        if r["reliability"] != "reliable":
            print(f"\033[90m{line}\033[0m")
        else:
            print(line)

    print(
        f"\nTop-2 comparison -> Opportunity: {top2_primary} | "
        f"Equal weights (1x1x1): {top2_equal} | Changed: {top2_changed}"
    )
    print(f"Saved results to {output_path}")
    return result


if __name__ == "__main__":
    score_opportunities()
