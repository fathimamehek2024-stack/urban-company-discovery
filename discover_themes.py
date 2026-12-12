"""Discover candidate repeat-booking themes from a stratified sample of clean_records.csv."""

import hashlib
import json
import os
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import BadRequestError, OpenAI

import config

PROMPT_VERSION = "themes_v1"
SAMPLE_FRACTION = 0.16
BATCH_SIZE = 22
VALID_NODES = {"N1", "N2", "N3", "N4", "unclear"}

SYSTEM_PROMPT = (
    "You are a qualitative UX & growth researcher analyzing customer feedback for Urban Company "
    "(an on-demand home services platform). Always respond with valid JSON only."
)


def build_batch_prompt(records: list[dict[str, str]]) -> str:
    """Build the theme-discovery prompt for a single batch of records."""
    formatted_records = "\n".join(
        f'- id="{r["id"]}": {r["text"]}' for r in records
    )
    return (
        "Analyze the customer feedback records below and propose candidate themes explaining "
        "WHY customers do or do not book Urban Company again (90-day repeat booking behavior).\n\n"
        "Connect each theme to one of these metric-tree nodes:\n"
        "- N1: need arises / customer doesn't notice a new need\n"
        "- N2: awareness — customer doesn't know UC offers the next service\n"
        "- N3: choice — customer turns to a local provider, neighbour, family, WhatsApp group, or competitor instead\n"
        "- N4: completion — customer abandons or gets diverted before booking completes\n"
        "- unclear: theme is relevant to repeat booking but doesn't clearly map to N1-N4\n\n"
        "Return a JSON object with a single key \"themes\" containing a list of theme candidates. "
        "Each item must have these exact keys:\n"
        '- "theme_name": short, specific theme title (3-7 words)\n'
        '- "one_line_definition": one concise sentence defining the theme\n'
        '- "metric_tree_node": one of "N1", "N2", "N3", "N4", "unclear"\n'
        '- "example_record_ids": list of 2-3 record ids from this batch that support the theme\n\n'
        f"Records:\n{formatted_records}"
    )


def stratified_sample(df: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """Draw a proportional stratified sample across sources using a fixed random seed."""
    samples = []
    for source, group in df.groupby("source", sort=True):
        n_take = max(1, round(len(group) * fraction))
        n_take = min(n_take, len(group))
        samples.append(group.sample(n=n_take, random_state=seed))
    sampled = pd.concat(samples, ignore_index=True)
    # Shuffle deterministically so batches mix sources
    return sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def get_batch_cache_path(batch_records: list[dict[str, str]]) -> Path:
    """Return deterministic cache path keyed by batch content hash and PROMPT_VERSION."""
    payload = json.dumps(batch_records, ensure_ascii=False, sort_keys=True)
    batch_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return config.CACHE_DIR / f"themes_{batch_hash}__{PROMPT_VERSION}.json"


def call_llm_for_batch(
    client: OpenAI,
    batch_records: list[dict[str, str]],
) -> list[dict]:
    """Call Groq LLM for a batch of records, using disk cache when available."""
    cache_path = get_batch_cache_path(batch_records)
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return cached.get("themes", [])

    raw_content = ""
    for attempt in range(3):
        use_json_mode = attempt < 2
        kwargs: dict = {
            "model": config.LLM_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_batch_prompt(batch_records)},
            ],
            "temperature": 0,
            "max_tokens": 2048,
        }
        if use_json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            response = client.chat.completions.create(**kwargs)
            raw_content = response.choices[0].message.content or "{}"
            if not use_json_mode:
                match = re.search(r"\{.*\}", raw_content, flags=re.DOTALL)
                if match:
                    raw_content = match.group(0)
            parsed = json.loads(raw_content)
            break
        except (BadRequestError, json.JSONDecodeError):
            if attempt == 2:
                raise
    else:
        parsed = {}

    themes = parsed.get("themes", []) if isinstance(parsed, dict) else parsed
    if not isinstance(themes, list):
        themes = []

    valid_ids = {r["id"] for r in batch_records}
    normalized: list[dict] = []
    for item in themes:
        if not isinstance(item, dict):
            continue
        node = str(item.get("metric_tree_node", "unclear")).strip()
        if node not in VALID_NODES:
            node = "unclear"
        example_ids = [
            str(rid) for rid in item.get("example_record_ids", []) if str(rid) in valid_ids
        ]
        normalized.append(
            {
                "theme_name": str(item.get("theme_name", "")).strip(),
                "one_line_definition": str(item.get("one_line_definition", "")).strip(),
                "metric_tree_node": node,
                "example_record_ids": example_ids,
            }
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(
            {
                "prompt_version": PROMPT_VERSION,
                "model": config.LLM_MODEL,
                "themes": normalized,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return normalized


def _normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", name.lower()).strip()


def _is_similar_theme(a: dict, b: dict) -> bool:
    """Return True if two theme proposals are near-identical."""
    name_a = _normalize_name(a["theme_name"])
    name_b = _normalize_name(b["theme_name"])
    if not name_a or not name_b:
        return False
    if name_a == name_b:
        return True

    tokens_a = set(name_a.split())
    tokens_b = set(name_b.split())
    jaccard = len(tokens_a & tokens_b) / len(tokens_a | tokens_b) if (tokens_a | tokens_b) else 0.0
    seq_ratio = SequenceMatcher(None, name_a, name_b).ratio()

    same_node = a["metric_tree_node"] == b["metric_tree_node"]
    if same_node and (seq_ratio >= 0.70 or jaccard >= 0.55):
        return True
    if seq_ratio >= 0.85:
        return True
    return False


def merge_themes(raw_proposals: list[dict]) -> list[dict]:
    """Deduplicate and merge near-identical theme proposals across batches."""
    clusters: list[dict] = []
    for prop in raw_proposals:
        if not prop.get("theme_name"):
            continue
        matched = None
        for cluster in clusters:
            if _is_similar_theme(prop, cluster):
                matched = cluster
                break
        if matched is None:
            clusters.append(
                {
                    "theme_name": prop["theme_name"],
                    "one_line_definition": prop["one_line_definition"],
                    "metric_tree_node": prop["metric_tree_node"],
                    "example_record_ids": list(dict.fromkeys(prop["example_record_ids"])),
                    "proposal_count": 1,
                }
            )
        else:
            matched["proposal_count"] += 1
            for rid in prop["example_record_ids"]:
                if rid not in matched["example_record_ids"]:
                    matched["example_record_ids"].append(rid)
            if len(prop["one_line_definition"]) > len(matched["one_line_definition"]):
                matched["one_line_definition"] = prop["one_line_definition"]

    # Sort by node then descending proposal_count
    clusters.sort(key=lambda c: (c["metric_tree_node"], -c["proposal_count"], c["theme_name"]))
    return clusters


def main() -> int:
    try:
        api_key = config.get_llm_api_key()
    except (ValueError, EnvironmentError) as exc:
        print(f"ERROR: {exc}")
        return 1

    clean_path = config.CLEAN_DIR / "clean_records.csv"
    df = pd.read_csv(clean_path, dtype={"id": "string", "source": "string"})
    relevant = df[df["excluded"] == False].copy()  # noqa: E712

    sampled = stratified_sample(relevant, SAMPLE_FRACTION, config.RANDOM_SEED)
    print("Stratified sample size per source:")
    for src, cnt in sampled["source"].value_counts().items():
        print(f"  {src:<16} {cnt:>4} / {(relevant['source'] == src).sum():>4}")

    records = [
        {"id": str(r.id), "text": str(r.text)}
        for r in sampled.itertuples(index=False)
    ]
    batches = [
        records[i : i + BATCH_SIZE] for i in range(0, len(records), BATCH_SIZE)
    ]

    client = OpenAI(api_key=api_key, base_url=config.LLM_BASE_URL)
    raw_proposals: list[dict] = []
    for idx, batch in enumerate(batches, start=1):
        batch_themes = call_llm_for_batch(client, batch)
        raw_proposals.extend(batch_themes)
        print(f"Batch {idx:>2}/{len(batches)}: {len(batch_themes)} theme proposals", flush=True)

    merged = merge_themes(raw_proposals)

    output_path = config.GOLDEN_DIR / "candidate_themes.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_payload = {
        "dataset_version": config.DATASET_VERSION,
        "prompt_version": PROMPT_VERSION,
        "model": config.LLM_MODEL,
        "random_seed": config.RANDOM_SEED,
        "total_relevant_records": int(len(relevant)),
        "sample_size": int(len(sampled)),
        "num_batches": len(batches),
        "raw_proposal_count": len(raw_proposals),
        "distinct_theme_count": len(merged),
        "themes": merged,
    }
    output_path.write_text(
        json.dumps(output_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\nTotal sample size: {len(sampled)}")
    print(f"Number of batches: {len(batches)}")
    print(f"Raw theme proposals before merging: {len(raw_proposals)}")
    print(f"Distinct themes after merging: {len(merged)}")
    print(f"\nSaved to {output_path}\n")
    print("=== Merged Candidate Themes ===")
    for i, t in enumerate(merged, start=1):
        print(
            f"{i:>2}. [{t['metric_tree_node']}] (x{t['proposal_count']}) "
            f"{t['theme_name']} — {t['one_line_definition']} "
            f"| examples: {t['example_record_ids'][:3]}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
