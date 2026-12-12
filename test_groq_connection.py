"""Connectivity and JSON-reliability smoke test for the Groq OpenAI-compatible API."""

import json
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

import config

TEST_INPUT = (
    "I used Urban Company once for AC service, it was fine, "
    "but I just call my local guy now for everything else."
)
EXPECTED_FIELDS = ("relevant", "category", "quote")


def build_prompt(text: str) -> str:
    """Build the extraction prompt using canonical categories from config."""
    allowed_categories = ", ".join([*config.CATEGORIES, "not stated"])
    return (
        "Analyze the customer feedback below and return ONLY a JSON object with these exact fields:\n"
        f'- "relevant": "yes" or "no"\n'
        f'- "category": one of: {allowed_categories}\n'
        '- "quote": a short verbatim or illustrative quote from the text\n\n'
        f'Feedback: "{text}"'
    )


def main() -> int:
    load_dotenv()

    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("LLM_MODEL")
    if not api_key:
        print("FAIL: GROQ_API_KEY is not set in .env or environment.")
        return 1
    if not model:
        print("FAIL: LLM_MODEL is not set in .env or environment.")
        return 1

    client = OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
    )

    raw_response = ""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a data extraction assistant. Respond with valid JSON only.",
                },
                {
                    "role": "user",
                    "content": build_prompt(TEST_INPUT),
                },
            ],
            response_format={"type": "json_object"},
            temperature=0,
        )
        raw_response = response.choices[0].message.content or ""
        print("Raw response:")
        print(raw_response)

        parsed = json.loads(raw_response)
        if not isinstance(parsed, dict):
            print(f"FAIL: Expected JSON object (dict), got {type(parsed).__name__}")
            return 1

        missing = [field for field in EXPECTED_FIELDS if field not in parsed]
        if missing:
            print(f"FAIL: Missing expected fields: {missing}")
            return 1

        print("PASS")
        return 0

    except Exception as exc:
        if raw_response:
            print("Raw response:")
            print(raw_response)
        print(f"FAIL: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
