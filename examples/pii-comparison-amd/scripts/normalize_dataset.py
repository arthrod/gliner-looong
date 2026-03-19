"""Normalize the JSONL dataset:
1. Lowercase all keys (top-level, items_used, masks)
2. Rename city_uf -> state_abbr
3. Remove empty fields (None, '', [], {})

Streams line-by-line to avoid memory issues.
"""

import json
import sys
from pathlib import Path

INPUT = Path(__file__).resolve().parent.parent / "output_with_rewards_uga_merge.jsonl"
OUTPUT = Path(__file__).resolve().parent.parent / "output_normalized.jsonl"

KEY_RENAMES = {
    "city_uf": "state_abbr",
}


def normalize_key(key: str) -> str:
    key_lower = key.lower()
    return KEY_RENAMES.get(key_lower, key_lower)


def is_empty(value) -> bool:
    return value is None or value == "" or value == [] or value == {}


def normalize_dict(d: dict) -> dict:
    return {normalize_key(k): v for k, v in d.items() if not is_empty(v)}


def normalize_record(record: dict) -> dict:
    normalized = {}
    for key, value in record.items():
        if is_empty(value):
            continue
        new_key = normalize_key(key)

        if new_key == "items_used" and isinstance(value, list):
            normalized[new_key] = [normalize_dict(item) for item in value]
        elif new_key == "masks" and isinstance(value, dict):
            normalized[new_key] = normalize_dict(value)
        else:
            normalized[new_key] = value

    return normalized


def main():
    count = 0
    with open(INPUT, "r") as fin, open(OUTPUT, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            normalized = normalize_record(record)
            fout.write(json.dumps(normalized, ensure_ascii=False) + "\n")
            count += 1
            if count % 100_000 == 0:
                print(f"Processed {count:,} records...", file=sys.stderr)

    print(f"Done. {count:,} records written to {OUTPUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
