"""
Small utilities (config loading, JSONL IO, tokenization, span finding).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import yaml


TOKEN_PATTERN = re.compile(r"\w+(?:[-_]\w+)*|\S", flags=re.UNICODE)


def tokenize(text: str) -> List[str]:
    """
    Word-ish tokenization similar to the Knowledgator GLiNER docs.
    Splits words and keeps punctuation as separate tokens.
    """
    return TOKEN_PATTERN.findall(text)


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def deterministic_split(u: str, seed: int, ratios: Tuple[float, float, float]) -> str:
    """
    Deterministic, streaming-friendly split assignment based on hashing.
    ratios = (train, val, test) should sum ~1.
    """
    assert len(ratios) == 3
    h = hashlib.sha256(f"{seed}:{u}".encode("utf-8")).hexdigest()
    # map to [0,1)
    x = int(h[:8], 16) / 2**32
    train_r, val_r, test_r = ratios
    if x < train_r:
        return "train"
    if x < train_r + val_r:
        return "val"
    return "test"


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def deep_update(base: Dict[str, Any], upd: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def parse_set_overrides(pairs: List[str]) -> Dict[str, Any]:
    """
    Parse --set key=value overrides where key can be dotted: a.b.c=123
    Values are parsed as JSON when possible.
    """
    out: Dict[str, Any] = {}
    for p in pairs:
        if "=" not in p:
            raise ValueError(f"Bad override {p!r}, expected key=value")
        k, v = p.split("=", 1)
        try:
            v_parsed = json.loads(v)
        except Exception:
            v_parsed = v
        # dotted assignment
        cur = out
        parts = k.split(".")
        for part in parts[:-1]:
            if part not in cur or not isinstance(cur[part], dict):
                cur[part] = {}
            cur = cur[part]
        cur[parts[-1]] = v_parsed
    return out


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True, help="Path to YAML config")
    p.add_argument("--set", dest="overrides", action="append", default=[],
                   help="Override config values, e.g. --set train.batch_size=8 --set wandb.enabled=true")
    return p


def load_config_with_overrides(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = load_yaml(Path(args.config))
    if args.overrides:
        ov = parse_set_overrides(args.overrides)
        cfg = deep_update(cfg, ov)
    return cfg
