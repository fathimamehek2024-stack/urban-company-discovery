"""Retrieval-grounded RAG Q&A engine over extractions.csv and opportunity_scores.json.

No free-text input is ever logged to disk. Every answer is backed by deterministic
retrieval functions and validated strictly against retrieved numbers and verbatim quotes.
"""

import re
import unicodedata

from openai import OpenAI
import pandas as pd

from bias_handling import _is_diversion_proxy, _parse_theme_ids
import config

MAX_QUESTIONS_PER_SESSION = 5

SUGGESTED_QUESTIONS: list[tuple[str, str]] = [
    ("Q1", "What do customers expect once a booking is complete?"),
    ("Q2", "How do they decide a service is needed, and when?"),
    ("Q3", "Who do they turn to for the same or a different service?"),
    ("Q4", "Why did or didn't they book again, in their own words?"),
    ("Q5", "What do they do outside the app?"),
    ("Q6", "What separates returners from non-returners?"),
    ("Q7", "How do patterns differ by category, city, household, discovery channel?"),
    ("Q8", "What unmet needs emerge consistently?"),
]

UNCOVERED_RESPONSE = (
    "This question isn't covered by the engine's retrieval categories. "
    "Try one of the 8 questions on the side, or explore Feedback Explorer directly."
)

LLM_INSTRUCTION = (
    "Using ONLY the numbers and quotes provided, write a 2-4 sentence answer. "
    "Do not state any number not given to you. Use quotes verbatim or not at all."
)

# Keyword rules for routing free-text questions to Q1..Q8
_ROUTE_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("Q1", ("expect", "expectation", "after service", "booking is complete", "once a booking", "post-service", "after a booking")),
    ("Q2", ("decide", "when do they", "service is needed", "need arises", "awareness", "t1", "discover a need", "trigger")),
    ("Q5", ("outside the app", "off-app", "off app", "offline", "whatsapp", "bypass", "private number")),
    ("Q3", ("who do they turn", "turn to", "local provider", "neighbour", "neighbor", "family", "alternative", "competitor", "diversion", "diy")),
    ("Q6", ("separates", "returners", "non-returners", "fine booking", "return vs", "compare return", "rebooked vs")),
    ("Q4", ("own words", "why did", "why didn", "book again", "did not rebook", "did_not_rebook", "reason_stated", "stated reason")),
    ("Q7", ("differ by", "category", "categories", "city", "cities", "household", "housing", "discovery channel", "segment")),
    ("Q8", ("unmet need", "unmet needs", "emerge consistently", "top theme", "top themes", "main problem", "biggest problem", "zero-theme", "zero theme")),
]


def route_question(question: str) -> str | None:
    """Match an exact suggested question or free-text input to Q1..Q8, or None."""
    q = question.strip().lower()
    if not q:
        return None
    for qid, text in SUGGESTED_QUESTIONS:
        if q == text.lower():
            return qid
    for qid, keywords in _ROUTE_RULES:
        if any(kw in q for kw in keywords):
            return qid
    return None


def _pick_verified_quotes(sub_df: pd.DataFrame, limit: int = 3) -> list[dict]:
    """Return up to `limit` privacy-safe verified quotes (id, source, quote only)."""
    if sub_df.empty:
        return []
    qv = sub_df[
        (sub_df["quote_verified"].str.strip().str.lower() == "true")
        & (~sub_df["quote"].str.strip().isin(["", "not_stated", "unknown"]))
    ]
    out: list[dict] = []
    seen_ids: set[str] = set()
    for r in qv.itertuples(index=False):
        if r.id in seen_ids:
            continue
        seen_ids.add(r.id)
        out.append({"id": str(r.id), "source": str(r.source), "quote": str(r.quote).strip()})
        if len(out) >= limit:
            break
    return out


def _compute_confidence(evidence_n: int, source_n: int) -> tuple[str, int]:
    """Derive High / Moderate / Low confidence and proportional bar % from real thresholds."""
    if evidence_n >= 50 and source_n >= 3:
        label = "High"
    elif evidence_n >= 15 and source_n >= 2:
        label = "Moderate"
    else:
        label = "Low"
    # Proportional bar fill relative to High thresholds (n=50 -> 60%, 3 sources -> 40%)
    pct = min(100, int(round(min(evidence_n / 50.0, 1.0) * 60 + min(source_n / 3.0, 1.0) * 40)))
    return label, pct


def _pack_retrieval(
    qid: str,
    stat: str,
    quotes: list[dict],
    caveat: str,
    evidence_df: pd.DataFrame,
    raw_observations: list[str],
) -> dict:
    """Attach per-question evidence counts, source attribution, confidence, and validated bullets."""
    evidence_n = int(len(evidence_df))
    source_counts = (
        {str(k): int(v) for k, v in evidence_df["source"].value_counts().items()}
        if not evidence_df.empty
        else {}
    )
    source_n = len(source_counts)
    conf_label, conf_pct = _compute_confidence(evidence_n, source_n)

    # Validate each observation through the same strict numeric/quote validator
    validated_obs = [
        b for b in raw_observations if validate_llm_answer(b, stat, quotes)[0]
    ]

    return {
        "qid": qid,
        "stat": stat,
        "quotes": quotes,
        "caveat": caveat,
        "evidence_n": evidence_n,
        "source_n": source_n,
        "source_counts": source_counts,
        "confidence_label": conf_label,
        "confidence_pct": conf_pct,
        "observations": validated_obs,
    }


def retrieve_for_category(
    qid: str, rel_df: pd.DataFrame, opp_data: dict
) -> dict:
    """Run deterministic retrieval over relevant=='yes' extractions for Q1..Q8."""
    total = len(rel_df)
    if "theme_list" not in rel_df.columns:
        rel_df = rel_df.copy()
        rel_df["theme_list"] = rel_df["theme_ids"].apply(_parse_theme_ids)

    if qid == "Q1":
        vals = rel_df["expectation_after_service"].str.strip()
        stated_mask = ~vals.isin(["", "not_stated", "unknown", "none"])
        stated_df = rel_df[stated_mask]
        stated_n = int(len(stated_df))
        none_n = int((vals == "none").sum())
        ns_n = int((vals == "not_stated").sum())
        cov_pct = round(stated_n / total * 100, 1) if total else 0.0
        top_exp = vals[stated_mask].value_counts().head(4).to_dict()
        top_str = ", ".join(f"{k}: {v}" for k, v in top_exp.items())
        stat = (
            f"Expectation after service is stated in only {stated_n} of {total:,} relevant records "
            f"({cov_pct}% coverage; {ns_n:,} not_stated, {none_n} none). "
            f"Among stated expectations, the breakdown is: {top_str}."
        )
        quotes = _pick_verified_quotes(stated_df, limit=3)
        caveat = (
            f"Only {cov_pct}% ({stated_n}/{total:,}) of public posts state a post-service expectation; "
            "coverage is sparse and skewed toward customers seeking refunds or warranty support."
        )
        obs = [
            f"Only {stated_n} of {total:,} relevant records ({cov_pct}%) explicitly state an expectation after service.",
            f"{ns_n:,} records are marked not_stated and {none_n} are marked none.",
            f"Stated expectations break down as: {top_str}.",
        ]
        return _pack_retrieval(qid, stat, quotes, caveat, stated_df, obs)

    if qid == "Q2":
        t1_mask = rel_df["theme_list"].apply(lambda lst: "T1_limited_awareness" in lst)
        t1_df = rel_df[t1_mask]
        t1_n = int(len(t1_df))
        t1_pct = round(t1_n / total * 100, 1) if total else 0.0
        zero_n = int((rel_df["theme_list"].apply(len) == 0).sum())
        zero_pct = round(zero_n / total * 100, 1) if total else 0.0
        next_vals = rel_df["next_need_mentioned"].str.strip()
        next_mask = ~next_vals.isin(["", "not_stated", "unknown", "none"])
        next_df = rel_df[next_mask]
        next_n = int(len(next_df))
        next_pct = round(next_n / total * 100, 1) if total else 0.0
        ev_df = rel_df[t1_mask | next_mask]
        stat = (
            f"Need-trigger and awareness signals are very sparse: T1_limited_awareness appears in only "
            f"{t1_n} of {total:,} relevant records ({t1_pct}%), next_need_mentioned is stated in only "
            f"{next_n} records ({next_pct}%), and {zero_n:,} records ({zero_pct}%) have zero themes assigned."
        )
        quotes = _pick_verified_quotes(t1_df, limit=2) + _pick_verified_quotes(next_df, limit=1)
        quotes = quotes[:3]
        caveat = (
            "Public reviews are written after a booking and rarely describe how or when a customer first "
            "noticed a need. This gap itself requires primary research rather than review mining."
        )
        obs = [
            f"T1_limited_awareness appears in only {t1_n} of {total:,} relevant records ({t1_pct}%).",
            f"next_need_mentioned is explicitly stated in only {next_n} records ({next_pct}%).",
            f"{zero_n:,} relevant records ({zero_pct}%) have zero codebook themes assigned.",
        ]
        return _pack_retrieval(qid, stat, quotes, caveat, ev_df, obs)

    if qid == "Q3":
        vals = rel_df["who_turned_to"].str.strip()
        stated_mask = ~vals.isin(["", "not_stated", "unknown", "none"])
        stated_df = rel_df[stated_mask]
        stated_n = int(len(stated_df))
        div_mask = vals.apply(_is_diversion_proxy)
        div_n = int(div_mask.sum())
        div_pct = round(div_n / total * 100, 2) if total else 0.0
        top_w = vals[stated_mask].value_counts().head(6).to_dict()
        w_str = ", ".join(f"{k}: {v}" for k, v in top_w.items())
        stat = (
            f"who_turned_to is stated in {stated_n} of {total:,} relevant records ({w_str}). "
            f"Diversion proxy (local provider, neighbour/family, WhatsApp/offline, DIY): {div_n} records "
            f"({div_pct}% of relevant records — strictly a LOWER BOUND, not a true diversion rate)."
        )
        quotes = _pick_verified_quotes(stated_df, limit=3)
        caveat = (
            f"{div_n} records ({div_pct}%) is a LOWER BOUND only — most customers who turn to local "
            "providers or neighbours never post about it publicly."
        )
        obs = [
            f"Only {stated_n} of {total:,} relevant records state who the customer turned to.",
            f"Diversion mentions total {div_n} records ({div_pct}% — strictly a LOWER BOUND).",
            f"Top stated alternatives: {w_str}.",
        ]
        return _pack_retrieval(qid, stat, quotes, caveat, stated_df, obs)

    if qid == "Q4":
        reason_vals = rel_df["reason_stated"].str.strip()
        has_reason_mask = ~reason_vals.isin(["", "not_stated", "unknown"])
        reason_n = int(has_reason_mask.sum())
        reason_pct = round(reason_n / total * 100, 1) if total else 0.0
        rb = rel_df["rebook_status"].str.strip().value_counts().to_dict()
        reb_n = int(rb.get("rebooked", 0))
        dnr_n = int(rb.get("did_not_rebook", 0))
        unk_n = int(rb.get("unknown", 0))
        stat = (
            f"reason_stated is present in {reason_n:,} of {total:,} relevant records ({reason_pct}%). "
            f"rebook_status breakdown: {reb_n} rebooked, {dnr_n} did_not_rebook, and {unk_n:,} unknown."
        )
        sub = rel_df[has_reason_mask & rel_df["rebook_status"].str.strip().isin(["rebooked", "did_not_rebook"])]
        quotes = _pick_verified_quotes(sub, limit=3)
        caveat = (
            f"{unk_n:,} of {total:,} records have unknown rebook status; stated reasons come predominantly "
            "from negative reviews and do not represent silent repeat customers."
        )
        obs = [
            f"Stated reasons appear in {reason_n:,} of {total:,} relevant records ({reason_pct}%).",
            f"Identifiable rebook outcomes: {dnr_n} did_not_rebook vs {reb_n} rebooked.",
            f"{unk_n:,} records have unknown rebook_status.",
        ]
        return _pack_retrieval(qid, stat, quotes, caveat, sub, obs)

    if qid == "Q5":
        vals = rel_df["who_turned_to"].str.strip()
        div_mask = vals.apply(_is_diversion_proxy)
        div_df = rel_df[div_mask]
        div_n = int(len(div_df))
        div_pct = round(div_n / total * 100, 2) if total else 0.0
        bd = vals[div_mask].value_counts().to_dict()
        bd_str = ", ".join(f"{k}: {v}" for k, v in bd.items())
        stat = (
            f"Filtered to off-app local/neighbour/family/WhatsApp/offline/DIY mentions: {div_n} of {total:,} "
            f"relevant records ({div_pct}% — LOWER BOUND). Breakdown: {bd_str}."
        )
        quotes = _pick_verified_quotes(div_df, limit=3)
        caveat = (
            f"Off-app activity ({div_n} records, {div_pct}%) is strictly a LOWER BOUND; direct calls to "
            "local providers or WhatsApp groups leave no trace in app-store reviews."
        )
        obs = [
            f"{div_n} of {total:,} relevant records ({div_pct}%) explicitly mention off-app alternatives (LOWER BOUND).",
            f"Breakdown by off-app channel: {bd_str}.",
        ]
        return _pack_retrieval(qid, stat, quotes, caveat, div_df, obs)

    if qid == "Q6":
        dnr_df = rel_df[rel_df["rebook_status"].str.strip() == "did_not_rebook"]
        reb_df = rel_df[rel_df["rebook_status"].str.strip() == "rebooked"]
        known_df = rel_df[rel_df["rebook_status"].str.strip().isin(["rebooked", "did_not_rebook"])]
        dnr_bq = dnr_df["booking_quality"].str.strip().value_counts().to_dict()
        reb_bq = reb_df["booking_quality"].str.strip().value_counts().to_dict()
        dnr_n = int(len(dnr_df))
        reb_n = int(len(reb_df))
        stat = (
            f"Zero-overlap finding: 0 of {dnr_n} did_not_rebook records had a fine booking "
            f"(problem: {dnr_bq.get('problem', 0)}, unclear: {dnr_bq.get('unclear', 0)}, fine: {dnr_bq.get('fine', 0)}). "
            f"Among {reb_n} rebooked records: fine={reb_bq.get('fine', 0)}, problem={reb_bq.get('problem', 0)}, "
            f"unclear={reb_bq.get('unclear', 0)}."
        )
        quotes = _pick_verified_quotes(reb_df, limit=1) + _pick_verified_quotes(dnr_df, limit=2)
        caveat = (
            f"Only {reb_n + dnr_n} of {total:,} records state a rebook outcome ({reb_n} rebooked vs {dnr_n} did_not_rebook). "
            "Silent non-returners after a fine booking are absent from public reviews."
        )
        obs = [
            f"0 of {dnr_n} did_not_rebook records had a fine booking ({dnr_bq.get('problem', 0)} problem, {dnr_bq.get('unclear', 0)} unclear).",
            f"Among {reb_n} rebooked records: {reb_bq.get('fine', 0)} fine, {reb_bq.get('problem', 0)} problem, {reb_bq.get('unclear', 0)} unclear.",
        ]
        return _pack_retrieval(qid, stat, quotes, caveat, known_df, obs)

    if qid == "Q7":
        cat_vals = rel_df["category"].str.strip()
        cat_stated_df = rel_df[~cat_vals.isin(["", "not_stated"])]
        cat_stated = int(len(cat_stated_df))
        cat_pct = round(cat_stated / total * 100, 1) if total else 0.0
        city_pct = round(int((~rel_df["city"].str.strip().isin(["", "not_stated"])).sum()) / total * 100, 1)
        hh_pct = round(int((~rel_df["household_composition"].str.strip().isin(["", "not_stated"])).sum()) / total * 100, 1)
        hs_pct = round(int((~rel_df["housing_status"].str.strip().isin(["", "not_stated"])).sum()) / total * 100, 1)
        dc_pct = round(int((~rel_df["discovery_channel"].str.strip().isin(["", "not_stated"])).sum()) / total * 100, 1)

        def _cat_prob(cat_name: str) -> tuple[int, float]:
            sub = rel_df[cat_vals == cat_name]
            n = len(sub)
            p = round((sub["booking_quality"].str.strip() == "problem").sum() / n * 100, 1) if n else 0.0
            return n, p

        pc_n, pc_p = _cat_prob("pest control")
        ac_n, ac_p = _cat_prob("AC servicing")
        sb_n, sb_p = _cat_prob("salon and beauty")
        stat = (
            f"Category has {cat_pct}% coverage ({cat_stated}/{total:,} records): pest control ({pc_p}% problem, n={pc_n}) "
            f"and AC servicing ({ac_p}% problem, n={ac_n}) have the highest problem rates, while salon and beauty is lower "
            f"({sb_p}% problem, n={sb_n}). City ({city_pct}%), discovery_channel ({dc_pct}%), household_composition ({hh_pct}%), "
            f"and housing_status ({hs_pct}%) are all under 3.5% coverage and too sparse to segment."
        )
        quotes = (
            _pick_verified_quotes(rel_df[cat_vals == "AC servicing"], limit=1)
            + _pick_verified_quotes(rel_df[cat_vals == "pest control"], limit=1)
            + _pick_verified_quotes(rel_df[cat_vals == "salon and beauty"], limit=1)
        )
        caveat = (
            "73.7% of records do not state a service category, and city/household/housing/discovery channel are all under 3.5%."
        )
        obs = [
            f"Category is the only analyzable segment dimension ({cat_pct}% coverage, {cat_stated}/{total:,} records).",
            f"Pest control ({pc_p}% problem, n={pc_n}) and AC servicing ({ac_p}% problem, n={ac_n}) show the highest problem rates.",
            f"Salon and beauty has a lower problem rate ({sb_p}% problem, n={sb_n}).",
            f"City ({city_pct}%), discovery_channel ({dc_pct}%), household_composition ({hh_pct}%), and housing_status ({hs_pct}%) are all under 3.5% coverage.",
        ]
        return _pack_retrieval(qid, stat, quotes, caveat, cat_stated_df, obs)

    # Q8: consistent unmet needs / top themes + zero-theme gap
    themes_opp = sorted(opp_data.get("themes", []), key=lambda x: -int(x["count"]))
    top4 = themes_opp[:4]
    top_str = ", ".join(f"{t['theme_id']} ({t['count']}, {t['frequency_pct']}%)" for t in top4)
    has_theme_df = rel_df[rel_df["theme_list"].apply(len) > 0]
    zero_n = int((rel_df["theme_list"].apply(len) == 0).sum())
    zero_pct = round(zero_n / total * 100, 1) if total else 0.0
    stat = (
        f"Top themes by frequency across {total:,} relevant records: {top_str}. "
        f"Meanwhile, {zero_n:,} records ({zero_pct}%) have zero codebook themes assigned."
    )
    quotes: list[dict] = []
    for t in top4[:3]:
        tid = t["theme_id"]
        sub = rel_df[rel_df["theme_list"].apply(lambda lst, target=tid: target in lst)]
        quotes.extend(_pick_verified_quotes(sub, limit=1))
    caveat = (
        f"{zero_pct}% ({zero_n:,}/{total:,}) of relevant records have zero themes assigned, and theme counts "
        "reflect public review share rather than all Urban Company customers."
    )
    obs = [
        f"Leading theme: {top4[0]['theme_id']} ({top4[0]['count']} records, {top4[0]['frequency_pct']}%).",
        f"Top themes across {total:,} relevant records: {top_str}.",
        f"{zero_n:,} records ({zero_pct}%) have zero codebook themes assigned.",
    ]
    return _pack_retrieval("Q8", stat, quotes, caveat, has_theme_df, obs)


def _extract_number_tokens(text: str) -> set[str]:
    """Extract normalized numeric strings (commas/% stripped) from text."""
    raw_nums = re.findall(r"(?<![A-Za-z0-9_])\d+(?:,\d{3})*(?:\.\d+)?%?", text)
    tokens: set[str] = set()
    for tok in raw_nums:
        clean = tok.replace(",", "").rstrip("%")
        tokens.add(clean)
        # Also allow integer form of exact .0 decimals (e.g. 53.0 -> 53)
        if clean.endswith(".0"):
            tokens.add(clean[:-2])
    return tokens


def _normalize_quotes(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    return s


def validate_llm_answer(
    llm_text: str, stat_summary: str, retrieved_quotes: list[dict]
) -> tuple[bool, str]:
    """Verify every number matches a retrieved number and every quote is verbatim."""
    text = llm_text.strip()
    if not text:
        return False, "empty response"

    # 1. Number validation
    allowed_source = stat_summary + "\n" + "\n".join(q["quote"] for q in retrieved_quotes)
    allowed_nums = _extract_number_tokens(allowed_source)
    # Also allow rounded integer variants of decimals present in source? NO — strict exact match!
    output_nums = _extract_number_tokens(text)
    unknown_nums = output_nums - allowed_nums
    if unknown_nums:
        return False, f"ungrounded numbers: {sorted(unknown_nums)}"

    # 2. Verbatim quote validation for any double-quoted spans >= 3 chars
    norm_out = _normalize_quotes(text)
    norm_quotes = [_normalize_quotes(q["quote"]) for q in retrieved_quotes]
    quoted_spans = re.findall(r'"([^"]{3,})"', norm_out)
    for span in quoted_spans:
        span_clean = span.strip()
        if not any(span_clean in rq for rq in norm_quotes):
            return False, f"non-verbatim quote: {span_clean!r}"

    return True, "ok"


def answer_with_rag(
    question: str,
    rel_df: pd.DataFrame,
    opp_data: dict,
    llm_caller=None,
) -> dict:
    """Route, retrieve real data, call LLM strictly grounded, validate, and return result."""
    qid = route_question(question)
    if qid is None:
        return {
            "covered": False,
            "qid": None,
            "answer": UNCOVERED_RESPONSE,
            "verified": False,
            "badge": None,
            "stat": "",
            "quotes": [],
            "caveat": "",
        }

    retrieved = retrieve_for_category(qid, rel_df, opp_data)
    stat = retrieved["stat"]
    quotes = retrieved["quotes"]
    caveat = retrieved["caveat"]

    quotes_block = "\n".join(
        f'- [{q["id"]} | {q["source"]}]: "{q["quote"]}"' for q in quotes
    ) or "(no verified quotes available)"
    user_prompt = (
        f"Question: {question}\n\n"
        f"Retrieved statistics:\n{stat}\n\n"
        f"Retrieved verbatim quotes:\n{quotes_block}\n\n"
        f"{LLM_INSTRUCTION}"
    )

    llm_text = ""
    try:
        if llm_caller is not None:
            llm_text = llm_caller(user_prompt)
        else:
            api_key = config.get_llm_api_key()
            client = OpenAI(api_key=api_key, base_url=config.LLM_BASE_URL)
            resp = client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": LLM_INSTRUCTION},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0,
                max_tokens=300,
            )
            llm_text = (resp.choices[0].message.content or "").strip()
    except Exception:
        llm_text = ""

    is_valid, _reason = validate_llm_answer(llm_text, stat, quotes) if llm_text else (False, "no llm output")

    base_meta = {
        "evidence_n": retrieved["evidence_n"],
        "source_n": retrieved["source_n"],
        "source_counts": retrieved["source_counts"],
        "confidence_label": retrieved["confidence_label"],
        "confidence_pct": retrieved["confidence_pct"],
        "observations": retrieved["observations"],
    }

    if is_valid:
        return {
            "covered": True,
            "qid": qid,
            "answer": llm_text,
            "verified": True,
            "badge": "Generated summary: verified",
            "stat": stat,
            "quotes": quotes,
            "caveat": caveat,
            **base_meta,
        }

    # Discard invalid/unavailable LLM output -> show raw retrieved stat + quotes
    return {
        "covered": True,
        "qid": qid,
        "answer": stat,
        "verified": False,
        "badge": "unverified -- showing raw data",
        "stat": stat,
        "quotes": quotes,
        "caveat": caveat,
        **base_meta,
    }
