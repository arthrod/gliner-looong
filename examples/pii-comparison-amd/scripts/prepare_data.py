#!/usr/bin/env python3
"""
Prepare datasets for the four-instance experiment suite.

Outputs (by default, under runtime.output_root/data/):
- canonical/{train,val,test}.jsonl
    Each row: {id, text, entities{label:[values]}, spans[{label,start,end,text}], meta, is_negative, source}

- gliner1/all/{train,val,test}.jsonl
    Each row: {id, tokenized_text:[...], ner:[[start_tok,end_tok,label],...], text, spans_char:[...], meta, is_negative, source}

- gliner2/all/{train,val,test}.jsonl
    Each row: {"input": text, "output": {"entities": {...}, "classifications":[...]}, "meta": {...}, "id":..., "is_negative":...}

This script is streaming-friendly and uses a deterministic hash split so you can
re-run it without holding the whole dataset in RAM.
"""

import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


import json
import os
from collections import defaultdict, Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from tqdm import tqdm

from scripts.utils import build_argparser, load_config_with_overrides, deterministic_split, tokenize, TOKEN_PATTERN, write_jsonl
from scripts.plugins import normalize_label_key, get_labels


def _as_list(x):
    if x is None:
        return []
    if isinstance(x, list):
        return x
    # sometimes HF stores JSON-serialized strings for nested objects
    if isinstance(x, str):
        try:
            v = json.loads(x)
            if isinstance(v, list):
                return v
        except Exception:
            return []
    return []


def extract_entities(items_used: Any) -> Dict[str, List[str]]:
    """
    items_used is expected to be a list[dict], where dict maps field->value (or null).
    We flatten across items (if multiple) into label -> list[str].
    """
    ents = defaultdict(list)
    for item in _as_list(items_used):
        if not isinstance(item, dict):
            continue
        for k, v in item.items():
            if v is None:
                continue
            if isinstance(v, (int, float)):
                v = str(v)
            if not isinstance(v, str):
                continue
            vv = v.strip()
            if not vv:
                continue
            lab = normalize_label_key(str(k))
            ents[lab].append(vv)

    # de-dup while preserving order
    out = {}
    for lab, vals in ents.items():
        seen = set()
        uniq = []
        for val in vals:
            if val in seen:
                continue
            seen.add(val)
            uniq.append(val)
        out[lab] = uniq
    return out


def find_token_spans(text: str, entities: Dict[str, List[str]]) -> Tuple[List[str], List[Tuple[int,int,str]], List[Dict[str, Any]]]:
    """
    Tokenize text, then locate entity values as token subsequences.
    Returns:
      tokens: List[str]
      ner: List[(start_tok, end_tok_inclusive, label)]
      spans_char: List[{label,start,end,text}]
    """
    # tokenization with offsets (via regex finditer)
    matches = list(TOKEN_PATTERN.finditer(text))
    tokens = [m.group(0) for m in matches]
    offsets = [(m.start(), m.end()) for m in matches]
    lower_tokens = [t.casefold() for t in tokens]

    ner = []
    spans_char = []
    for lab, vals in entities.items():
        for val in vals:
            val_toks = tokenize(val)
            if not val_toks:
                continue
            val_lower = [t.casefold() for t in val_toks]

            # find all matches
            n = len(tokens)
            m = len(val_toks)
            for i in range(0, n - m + 1):
                if lower_tokens[i:i+m] == val_lower:
                    j = i + m - 1
                    ner.append((i, j, lab))
                    start_char = offsets[i][0]
                    end_char = offsets[j][1]
                    spans_char.append({
                        "label": lab,
                        "start": start_char,
                        "end": end_char,
                        "text": text[start_char:end_char],
                    })
    return tokens, ner, spans_char


def main():
    ap = build_argparser()
    args = ap.parse_args()
    cfg = load_config_with_overrides(args)

    runtime = cfg.get("runtime", {})
    data_cfg = cfg.get("data", {})

    out_root = Path(runtime.get("output_root", "./")).expanduser().resolve()
    out_data = out_root / "data"
    out_data.mkdir(parents=True, exist_ok=True)

    # output paths
    canonical_dir = out_data / "canonical"
    gliner1_dir = out_data / "gliner1" / "all"
    gliner2_dir = out_data / "gliner2" / "all"

    force = bool(data_cfg.get("force_rebuild", False))
    if (canonical_dir / "train.jsonl").exists() and not force:
        print(f"[prepare_data] Found existing prepared data under {canonical_dir}. Skipping (set data.force_rebuild=true to rebuild).")
        return

    # HF dataset loading
    hf_name = data_cfg["hf_dataset"]
    hf_split = data_cfg.get("hf_split", "train")
    streaming = bool(data_cfg.get("streaming", True))

    text_field = data_cfg.get("text_field", "generated_sample_PII")
    masked_field = data_cfg.get("masked_text_field", "generated_sample_masked")
    ann_field = data_cfg.get("annotation_field", "items_used")
    id_field = data_cfg.get("id_field", "_id")

    ratios = (
        float(data_cfg.get("train_ratio", 0.98)),
        float(data_cfg.get("val_ratio", 0.01)),
        float(data_cfg.get("test_ratio", 0.01)),
    )
    seed = int(data_cfg.get("seed", 42))
    max_examples = data_cfg.get("max_examples", None)
    if max_examples is not None:
        max_examples = int(max_examples)

    add_masked_neg = bool(data_cfg.get("add_masked_negatives", True))
    meta_fields = data_cfg.get("meta_fields", ["timestamp", "context", "medium", "intent", "style", "_model_clean_generator"])

    # labels universe we care about (pii_all by default)
    label_set_name = data_cfg.get("label_set", "pii_all")
    labels_universe = get_labels(label_set_name, extra_labels=data_cfg.get("extra_labels", None))
    labels_universe = set(labels_universe)

    print(f"[prepare_data] Loading HF dataset {hf_name} split={hf_split} streaming={streaming}")
    from datasets import load_dataset  # imported lazily so users can install deps first
    ds = load_dataset(hf_name, split=hf_split, streaming=streaming)

    # Writers (we buffer in lists per split for final write)
    buffers = {
        "train": {"canonical": [], "gliner1": [], "gliner2": []},
        "val": {"canonical": [], "gliner1": [], "gliner2": []},
        "test": {"canonical": [], "gliner1": [], "gliner2": []},
    }

    # stats
    label_counts = Counter()
    span_len_chars = []
    n_rows = 0

    def add_example(split: str, ex: Dict[str, Any], ex_gliner1: Dict[str, Any], ex_gliner2: Dict[str, Any]):
        buffers[split]["canonical"].append(ex)
        buffers[split]["gliner1"].append(ex_gliner1)
        buffers[split]["gliner2"].append(ex_gliner2)

    it = ds
    if not streaming:
        it = tqdm(ds, total=len(ds))
    else:
        it = tqdm(ds)

    for row in it:
        n_rows += 1
        if max_examples is not None and n_rows > max_examples:
            break

        ex_id = row.get(id_field, None)
        if ex_id is None:
            ex_id = str(n_rows)

        text = row.get(text_field, None)
        if text is None:
            # fallback: try a few common spellings
            for cand in ["generated_sample_PII", "text", "input", "sample"]:
                if cand in row:
                    text = row[cand]
                    break
        if not isinstance(text, str) or not text.strip():
            continue
        text = text.strip()

        items_used = row.get(ann_field, None)
        entities = extract_entities(items_used)

        # Keep only labels we care about
        entities = {lab: vals for lab, vals in entities.items() if lab in labels_universe}

        # meta
        meta = {}
        for f in meta_fields:
            if f in row:
                meta[f] = row[f]

        # compute spans for canonical + gliner1
        tokens, ner, spans_char = find_token_spans(text, entities)

        for sp in spans_char:
            label_counts[sp["label"]] += 1
            span_len_chars.append(sp["end"] - sp["start"])

        # deterministic split
        split = deterministic_split(str(ex_id), seed=seed, ratios=ratios)

        # canonical record
        canonical = {
            "id": str(ex_id),
            "text": text,
            "entities": entities,
            "spans": spans_char,
            "meta": meta,
            "is_negative": False,
            "source": "pii",
        }

        # gliner1 record
        gliner1 = {
            "id": str(ex_id),
            "text": text,
            "tokenized_text": tokens,
            "ner": [[a, b, lab] for (a, b, lab) in ner],
            "spans_char": spans_char,  # for eval convenience
            "meta": meta,
            "is_negative": False,
            "source": "pii",
        }

        # gliner2 record (training-data-format style)
        present_labels = sorted([lab for lab, vals in entities.items() if vals])
        classifications = [
            {"task": "has_pii", "labels": ["no", "yes"], "true_label": ["yes"]},
            {"task": "pii_types", "labels": sorted(list(labels_universe)), "true_label": present_labels},
        ]
        gliner2 = {
            "id": str(ex_id),
            "input": text,
            "output": {
                "entities": entities,
                "classifications": classifications,
            },
            "meta": meta,
            "is_negative": False,
            "source": "pii",
        }

        add_example(split, canonical, gliner1, gliner2)

        # Optionally add masked negatives
        if add_masked_neg:
            masked = row.get(masked_field, None)
            if isinstance(masked, str):
                masked = masked.strip()
                if masked and masked != text:
                    mid = f"{ex_id}::masked"
                    split2 = deterministic_split(mid, seed=seed, ratios=ratios)
                    canonical_n = {
                        "id": str(mid),
                        "text": masked,
                        "entities": {},
                        "spans": [],
                        "meta": meta,
                        "is_negative": True,
                        "source": "masked",
                    }
                    gliner1_n = {
                        "id": str(mid),
                        "text": masked,
                        "tokenized_text": tokenize(masked),  # tokenize without offsets is fine for negatives
                        "ner": [],
                        "spans_char": [],
                        "meta": meta,
                        "is_negative": True,
                        "source": "masked",
                    }
                    gliner2_n = {
                        "id": str(mid),
                        "input": masked,
                        "output": {
                            "entities": {},
                            "classifications": [
                                {"task": "has_pii", "labels": ["no", "yes"], "true_label": ["no"]},
                                {"task": "pii_types", "labels": sorted(list(labels_universe)), "true_label": []},
                            ],
                        },
                        "meta": meta,
                        "is_negative": True,
                        "source": "masked",
                    }
                    add_example(split2, canonical_n, gliner1_n, gliner2_n)

    # write files
    print("[prepare_data] Writing JSONL outputs...")
    for split in ["train", "val", "test"]:
        write_jsonl(canonical_dir / f"{split}.jsonl", buffers[split]["canonical"])
        write_jsonl(gliner1_dir / f"{split}.jsonl", buffers[split]["gliner1"])
        write_jsonl(gliner2_dir / f"{split}.jsonl", buffers[split]["gliner2"])

    stats = {
        "n_rows_processed": n_rows,
        "label_counts": dict(label_counts),
        "span_len_chars": {
            "count": len(span_len_chars),
            "mean": (sum(span_len_chars) / len(span_len_chars)) if span_len_chars else 0.0,
            "p50": sorted(span_len_chars)[len(span_len_chars)//2] if span_len_chars else 0,
            "p90": sorted(span_len_chars)[int(len(span_len_chars)*0.9)] if span_len_chars else 0,
            "p99": sorted(span_len_chars)[int(len(span_len_chars)*0.99)] if span_len_chars else 0,
            "max": max(span_len_chars) if span_len_chars else 0,
        }
    }
    (out_data / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))

    print(f"[prepare_data] Done. Data root: {out_data}")
    print(f"[prepare_data] Stats written to {out_data / 'stats.json'}")


if __name__ == "__main__":
    main()
