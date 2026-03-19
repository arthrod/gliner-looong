#!/usr/bin/env python3
"""
Evaluate a GLiNER model on a test set.

Usage (plug-and-play):
    # Evaluate a pretrained model on default PII labels with your own test data
    python scripts/evaluate.py --test-data test.jsonl

    # Evaluate a finetuned checkpoint
    python scripts/evaluate.py --test-data test.jsonl --checkpoint runs/my_model/model

    # Use GLiNER v1 instead
    python scripts/evaluate.py --test-data test.jsonl --model-type gliner1 --base-model numind/NER_deberta_v3_large

    # Full control with config file
    python scripts/evaluate.py --config configs/instance3_gliner2_full.yaml --checkpoint runs/my_model/model

Outputs:
    - runs/<run_name>/eval_predictions.jsonl
    - runs/<run_name>/metrics_summary.json
"""

import os, sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from collections import defaultdict

from scripts.utils import load_yaml, deep_update, parse_set_overrides, iter_jsonl
from scripts.plugins import (
    get_labels,
    get_descriptions,
    LABEL_SETS,
    DEFAULT_DESCRIPTIONS,
)
from scripts.metrics import Span, compute_all_metrics, metrics_by_length


DEFAULT_CONFIG = {
    "experiment": {
        "name": "eval_run",
        "model_type": "gliner2",
    },
    "runtime": {
        "output_root": ".",
    },
    "data": {
        "prepared_root": "./data",
    },
    "eval": {
        "label_set": "pii_all",
        "include_descriptions": True,
        "iou_threshold": 0.5,
        "fuzzy_threshold": 90,
        "max_examples": None,
        "threshold": 0.5,
    },
    "train": {
        "label_set": "pii_all",
        "include_descriptions": True,
    },
    "wandb": {
        "enabled": False,
        "project": "pii-gliner",
        "entity": None,
    },
}

DEFAULT_BASE_MODELS = {
    "gliner2": "fastino/gliner2-base-v1",
    "gliner1": "numind/NER_deberta_v3_large",
}

MODEL_PRESETS = {
    "nvidia-pii": {
        "base_model": "nvidia/gliner-PII",
        "model_type": "gliner1",
        "threshold": 0.3,
    },
    "gliner2-multi": {
        "base_model": "fastino/gliner2-multi-v1",
        "model_type": "gliner2",
    },
    "gliner2-base": {"base_model": "fastino/gliner2-base-v1", "model_type": "gliner2"},
    "urchade-pii": {
        "base_model": "urchade/gliner_multi_pii-v1",
        "model_type": "gliner1",
        "threshold": 0.3,
    },
}


def load_config(path: Optional[Path], overrides: List[str]) -> Dict[str, Any]:
    if path and path.exists():
        cfg = load_yaml(path)
    else:
        cfg = dict(DEFAULT_CONFIG)
    if overrides:
        cfg = deep_update(cfg, parse_set_overrides(overrides))
    return cfg


def parse_labels_arg(labels_arg: Optional[str]) -> Optional[List[str]]:
    if not labels_arg:
        return None
    if labels_arg in LABEL_SETS:
        return get_labels(labels_arg)
    return [l.strip() for l in labels_arg.split(",") if l.strip()]


def parse_descriptions_arg(
    desc_arg: Optional[str], labels: List[str]
) -> Dict[str, str]:
    if not desc_arg:
        return {
            l: DEFAULT_DESCRIPTIONS.get(l, f"Entity of type '{l}'.") for l in labels
        }
    pairs = [p.strip() for p in desc_arg.split("||") if p.strip()]
    d = {}
    for p in pairs:
        if "=" in p:
            k, v = p.split("=", 1)
            d[k.strip()] = v.strip()
    for l in labels:
        if l not in d:
            d[l] = DEFAULT_DESCRIPTIONS.get(l, f"Entity of type '{l}'.")
    return d


def main():
    ap = argparse.ArgumentParser(
        description="Evaluate a GLiNER model on a test set.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick eval with preset models
  %(prog)s --preset nvidia-pii --test-data test.jsonl
  %(prog)s --preset gliner2-multi --test-data test.jsonl

  # Custom model
  %(prog)s --test-data test.jsonl --checkpoint runs/my_model/model
  %(prog)s --test-data test.jsonl --labels "name,email,phone"
  %(prog)s --config configs/instance3_gliner2_full.yaml --checkpoint runs/my_model/model

Available presets: nvidia-pii, gliner2-multi, gliner2-base, urchade-pii
        """,
    )
    ap.add_argument(
        "--preset",
        type=str,
        choices=list(MODEL_PRESETS.keys()),
        default=None,
        help="Model preset (nvidia-pii, gliner2-multi, gliner2-base, urchade-pii)",
    )
    ap.add_argument(
        "--config", type=str, default=None, help="Path to YAML config (optional)"
    )
    ap.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint (default: use base model)",
    )
    ap.add_argument(
        "--base-model",
        type=str,
        default=None,
        help="Base model to use if no checkpoint (default: gliner2-base)",
    )
    ap.add_argument(
        "--model-type",
        type=str,
        choices=["gliner1", "gliner2"],
        default=None,
        help="Model type",
    )
    ap.add_argument(
        "--test-data",
        type=str,
        default=None,
        help="Path to test.jsonl (bypasses prepared data)",
    )
    ap.add_argument(
        "--labels",
        type=str,
        default=None,
        help="Comma-separated labels or label_set name (e.g., 'pii_all')",
    )
    ap.add_argument(
        "--label-set",
        type=str,
        default=None,
        help="Label set name (pii_short, pii_long, pii_all)",
    )
    ap.add_argument(
        "--descriptions",
        type=str,
        default=None,
        help="Label descriptions as 'label=desc||label2=desc2'",
    )
    ap.add_argument(
        "--include-descriptions",
        type=lambda x: x.lower() in ("1", "true", "yes"),
        default=None,
        help="Use descriptions (default: True)",
    )
    ap.add_argument(
        "--threshold", type=float, default=None, help="Detection threshold (gliner1)"
    )
    ap.add_argument(
        "--iou-threshold",
        type=float,
        default=None,
        help="IoU threshold for span matching",
    )
    ap.add_argument(
        "--max-examples", type=int, default=None, help="Max examples to evaluate"
    )
    ap.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: runs/<name>)",
    )
    ap.add_argument("--run-name", type=str, default=None, help="Run name for outputs")
    ap.add_argument(
        "--wandb",
        type=lambda x: x.lower() in ("1", "true", "yes"),
        default=None,
        help="Enable W&B logging",
    )
    ap.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Config override: --set key=value",
    )
    args = ap.parse_args()

    cfg = load_config(Path(args.config) if args.config else None, args.overrides)

    exp = cfg.get("experiment", {})
    runtime = cfg.get("runtime", {})
    data_cfg = cfg.get("data", {})
    eval_cfg = cfg.get("eval", {})
    train_cfg = cfg.get("train", {})
    wandb_cfg = cfg.get("wandb", {})

    preset = MODEL_PRESETS.get(args.preset, {}) if args.preset else {}
    run_name = args.run_name or exp.get("name", args.preset or "eval_run")
    model_type = (
        args.model_type or preset.get("model_type") or exp.get("model_type", "gliner2")
    )
    base_model = args.base_model or preset.get("base_model")
    threshold = (
        args.threshold if args.threshold is not None else preset.get("threshold")
    )

    out_root = Path(runtime.get("output_root", "./")).expanduser().resolve()
    if args.output_dir:
        run_dir = Path(args.output_dir).expanduser().resolve()
    else:
        run_dir = out_root / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "eval_config_resolved.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2)
    )

    use_wandb = (
        args.wandb if args.wandb is not None else bool(wandb_cfg.get("enabled", False))
    )
    if use_wandb:
        import wandb

        wandb.init(
            project=wandb_cfg.get("project", "pii-gliner"),
            entity=wandb_cfg.get("entity", None),
            name=wandb_cfg.get("run_name", run_name + "-eval"),
            config=cfg,
        )

    if args.test_data:
        test_path = Path(args.test_data).expanduser().resolve()
        if not test_path.exists():
            raise FileNotFoundError(f"Test data not found: {test_path}")
    else:
        prepared_root = Path(
            data_cfg.get("prepared_root", out_root / "data")
        ).expanduser()
        test_path = prepared_root / "canonical" / "test.jsonl"
        if not test_path.exists():
            raise FileNotFoundError(
                f"Missing prepared test data: {test_path}. Run scripts/prepare_data.py first or use --test-data."
            )

    label_set_name = args.label_set or eval_cfg.get(
        "label_set", train_cfg.get("label_set", "pii_all")
    )
    if args.labels:
        parsed = parse_labels_arg(args.labels)
        labels = (
            parsed
            if parsed
            else get_labels(
                label_set_name, extra_labels=eval_cfg.get("extra_labels", None)
            )
        )
    else:
        labels = get_labels(
            label_set_name, extra_labels=eval_cfg.get("extra_labels", None)
        )

    include_desc = (
        args.include_descriptions
        if args.include_descriptions is not None
        else bool(
            eval_cfg.get(
                "include_descriptions", train_cfg.get("include_descriptions", True)
            )
        )
    )
    if args.descriptions:
        labels_or_desc = parse_descriptions_arg(args.descriptions, labels)
    else:
        labels_or_desc = get_descriptions(
            labels,
            include_descriptions=include_desc,
            override=eval_cfg.get("descriptions_override", None),
        )

    ckpt = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else None
    if not base_model:
        base_model = DEFAULT_BASE_MODELS.get(model_type)

    if model_type == "gliner2":
        from gliner2 import GLiNER2

        if ckpt and ckpt.exists():
            print(f"[evaluate] Loading GLiNER2 from checkpoint: {ckpt}")
            model = GLiNER2.from_pretrained(str(ckpt))
        else:
            print(f"[evaluate] Loading GLiNER2 base model: {base_model}")
            model = GLiNER2.from_pretrained(base_model)

        def predict(text: str):
            try:
                return model.extract_entities(
                    text, labels_or_desc, include_confidence=True, include_spans=True
                )
            except TypeError:
                try:
                    return model.extract_entities(
                        text, labels_or_desc, include_spans=True
                    )
                except Exception:
                    return model.extract_entities(text, labels_or_desc)
    elif model_type == "gliner1":
        from gliner import GLiNER

        if ckpt and ckpt.exists():
            print(f"[evaluate] Loading GLiNER1 from checkpoint: {ckpt}")
            model = GLiNER.from_pretrained(str(ckpt))
        else:
            print(f"[evaluate] Loading GLiNER1 base model: {base_model}")
            model = GLiNER.from_pretrained(base_model)
        thr = float(
            threshold if threshold is not None else eval_cfg.get("threshold", 0.5)
        )

        def predict(text: str):
            if hasattr(model, "predict_entities"):
                return model.predict_entities(text, labels, threshold=thr)
            return model.predict(text, labels)
    else:
        raise ValueError(f"Unknown model_type={model_type}")

    max_examples = (
        args.max_examples
        if args.max_examples is not None
        else eval_cfg.get("max_examples", None)
    )
    if max_examples is not None:
        max_examples = int(max_examples)

    pred_path = run_dir / "eval_predictions.jsonl"
    out_f = pred_path.open("w", encoding="utf-8")

    gold_all: List[Span] = []
    pred_all: List[Span] = []
    n_examples = 0

    det_gold = []
    det_pred = []

    substring_ok = 0
    substring_total = 0

    t0 = time.time()
    for row in iter_jsonl(test_path):
        n_examples += 1
        if max_examples is not None and n_examples > max_examples:
            break

        text = row["text"]
        gold_spans_raw = row.get("spans", [])
        if not gold_spans_raw and "entities" in row:
            entities = row["entities"]
            gold_spans_raw = []
            for lab, vals in entities.items():
                if not isinstance(vals, list):
                    continue
                for v in vals:
                    if not isinstance(v, str):
                        continue
                    start = text.find(v)
                    if start >= 0:
                        gold_spans_raw.append(
                            {
                                "label": lab,
                                "start": start,
                                "end": start + len(v),
                                "text": v,
                            }
                        )

        gold_spans = [
            Span(
                label=s["label"],
                start=int(s["start"]),
                end=int(s["end"]),
                text=s["text"],
            )
            for s in gold_spans_raw
        ]
        gold_spans = [s for s in gold_spans if s.label in labels]

        raw = predict(text)

        pred_spans: List[Span] = []
        if model_type == "gliner2":
            ents = raw.get("entities", raw) if isinstance(raw, dict) else raw
            if isinstance(ents, dict):
                for lab, items in ents.items():
                    if lab not in labels:
                        continue
                    if not isinstance(items, list):
                        continue
                    for it in items:
                        if isinstance(it, str):
                            start = text.find(it)
                            end = start + len(it) if start >= 0 else -1
                            pred_spans.append(
                                Span(
                                    label=lab,
                                    start=start,
                                    end=end,
                                    text=it,
                                    confidence=None,
                                )
                            )
                        elif isinstance(it, dict):
                            t = it.get("text", "")
                            start = it.get("start", -1)
                            end = it.get("end", -1)
                            conf = it.get("confidence", it.get("score", None))
                            pred_spans.append(
                                Span(
                                    label=lab,
                                    start=int(start),
                                    end=int(end),
                                    text=t,
                                    confidence=conf,
                                )
                            )
        else:
            if isinstance(raw, list):
                for it in raw:
                    if not isinstance(it, dict):
                        continue
                    lab = it.get("label") or it.get("entity") or it.get("type")
                    if lab not in labels:
                        continue
                    pred_spans.append(
                        Span(
                            label=lab,
                            start=int(it.get("start", -1)),
                            end=int(it.get("end", -1)),
                            text=str(it.get("text", "")),
                            confidence=it.get("score", it.get("confidence", None)),
                        )
                    )

        for ps in pred_spans:
            if ps.start >= 0 and ps.end >= 0 and ps.end <= len(text):
                substring_total += 1
                if text[ps.start : ps.end] == ps.text:
                    substring_ok += 1

        gold_all.extend(gold_spans)
        pred_all.extend([p for p in pred_spans if p.start >= 0 and p.end >= 0])

        det_gold.append(1 if len(gold_spans) > 0 else 0)
        det_pred.append(1 if len(pred_spans) > 0 else 0)

        out_f.write(
            json.dumps(
                {
                    "id": row.get("id", n_examples),
                    "text": text,
                    "gold_spans": [s.__dict__ for s in gold_spans],
                    "pred_spans": [s.__dict__ for s in pred_spans],
                    "meta": row.get("meta", {}),
                    "is_negative": row.get("is_negative", False),
                },
                ensure_ascii=False,
            )
            + "\n"
        )

    out_f.close()
    seconds = time.time() - t0

    iou_thr = float(
        args.iou_threshold
        if args.iou_threshold is not None
        else eval_cfg.get("iou_threshold", 0.5)
    )
    fuzzy_thr = int(eval_cfg.get("fuzzy_threshold", 90))
    summary = compute_all_metrics(
        gold_all, pred_all, iou_threshold=iou_thr, fuzzy_threshold=fuzzy_thr
    )
    summary["by_length"] = metrics_by_length(gold_all, pred_all, iou_threshold=iou_thr)
    summary["runtime"] = {
        "n_examples": n_examples,
        "seconds": seconds,
        "examples_per_sec": (n_examples / seconds) if seconds > 0 else None,
    }
    summary["substring_rate"] = (
        (substring_ok / substring_total) if substring_total else None
    )

    tp = sum(1 for g, p in zip(det_gold, det_pred) if g == 1 and p == 1)
    fp = sum(1 for g, p in zip(det_gold, det_pred) if g == 0 and p == 1)
    fn = sum(1 for g, p in zip(det_gold, det_pred) if g == 1 and p == 0)
    tn = sum(1 for g, p in zip(det_gold, det_pred) if g == 0 and p == 0)
    det_p = tp / (tp + fp) if (tp + fp) else 0.0
    det_r = tp / (tp + fn) if (tp + fn) else 0.0
    det_f1 = 2 * det_p * det_r / (det_p + det_r) if (det_p + det_r) else 0.0
    det_acc = (tp + tn) / max(1, len(det_gold))
    summary["pii_detection"] = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": det_p,
        "recall": det_r,
        "f1": det_f1,
        "accuracy": det_acc,
    }

    (run_dir / "metrics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )

    if use_wandb:
        import wandb

        wandb.log(
            {
                "eval/strict_f1": summary["strict"]["f1"],
                "eval/overlap_f1": summary["overlap"]["f1"],
                "eval/text_exact_f1": summary["text_exact"]["f1"],
                "eval/text_fuzzy_f1": summary["text_fuzzy"]["f1"],
                "eval/pii_detection_f1": summary["pii_detection"]["f1"],
                "eval/substring_rate": summary["substring_rate"],
                "eval/examples_per_sec": summary["runtime"]["examples_per_sec"],
            }
        )
        wandb.finish()

    print(f"[evaluate] Wrote predictions to: {pred_path}")
    print(f"[evaluate] Wrote summary to: {run_dir / 'metrics_summary.json'}")
    print(
        json.dumps(
            {
                "strict_f1": summary["strict"]["f1"],
                "overlap_f1": summary["overlap"]["f1"],
                "text_exact_f1": summary["text_exact"]["f1"],
                "text_fuzzy_f1": summary["text_fuzzy"]["f1"],
                "substring_rate": summary["substring_rate"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
