#!/usr/bin/env python3
"""
Train GLiNER2 (Instance 3 and 4).

This script is intentionally config-driven and tries to be resilient to minor API
differences across GLiNER2 versions.

It supports LoRA via TrainingConfig parameters (use_lora, lora_r, lora_alpha, lora_dropout,
save_adapter_only) as documented in GLiNER2 training examples. 

Recommended to launch with accelerate for multi-GPU:
  accelerate launch scripts/train_gliner2.py --config configs/instance4_gliner2_lora_multitask.yaml
"""

import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from scripts.utils import build_argparser, load_config_with_overrides, iter_jsonl
from scripts.plugins import get_labels, get_descriptions


def seed_everything(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def main():
    ap = build_argparser()
    args = ap.parse_args()
    cfg = load_config_with_overrides(args)

    exp = cfg.get("experiment", {})
    runtime = cfg.get("runtime", {})
    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("train", {})
    wandb_cfg = cfg.get("wandb", {})

    run_name = exp.get("name", "instance_gliner2")
    out_root = Path(runtime.get("output_root", "./")).expanduser().resolve()
    run_dir = out_root / "runs" / run_name
    model_dir = run_dir / "model"
    run_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    # Save resolved config for reproducibility
    (run_dir / "config_resolved.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2))

    seed = int(train_cfg.get("seed", 42))
    seed_everything(seed)

    # W&B
    use_wandb = bool(wandb_cfg.get("enabled", True))
    if use_wandb:
        import wandb
        wandb.init(
            project=wandb_cfg.get("project", "pii-gliner"),
            entity=wandb_cfg.get("entity", None),
            name=wandb_cfg.get("run_name", run_name),
            config=cfg,
        )

    # Paths to prepared data
    prepared_root = Path(data_cfg.get("prepared_root", out_root / "data")).expanduser()
    train_path = prepared_root / "gliner2" / "all" / "train.jsonl"
    val_path = prepared_root / "gliner2" / "all" / "val.jsonl"

    if not train_path.exists():
        raise FileNotFoundError(f"Missing prepared data: {train_path}. Run scripts/prepare_data.py first.")

    # Load JSONL -> rows
    max_train = train_cfg.get("max_train_examples")
    max_val = train_cfg.get("max_val_examples")

    def load_rows(path: Path, limit: int | None):
        rows = []
        for i, r in enumerate(iter_jsonl(path)):
            rows.append(r)
            if limit is not None and i + 1 >= int(limit):
                break
        return rows

    train_rows = load_rows(train_path, max_train)
    val_rows = load_rows(val_path, max_val)

    # Filter negatives if desired
    include_neg = bool(train_cfg.get("include_negatives", True))
    if not include_neg:
        train_rows = [r for r in train_rows if not r.get("is_negative", False)]
        val_rows = [r for r in val_rows if not r.get("is_negative", False)]

    # Labels + descriptions
    label_set = train_cfg.get("label_set", "pii_all")
    extra_labels = train_cfg.get("extra_labels", None)
    labels = get_labels(label_set, extra_labels=extra_labels)
    include_desc = bool(train_cfg.get("include_descriptions", True))
    descriptions_override = train_cfg.get("descriptions_override", None)
    labels_or_desc = get_descriptions(labels, include_descriptions=include_desc, override=descriptions_override)

    include_classification = bool(train_cfg.get("include_classification", False))

    # Build InputExample objects
    try:
        from gliner2.training.data import InputExample, TrainingDataset
        from gliner2.training.trainer import GLiNER2Trainer, TrainingConfig
        from gliner2 import GLiNER2
    except Exception as e:
        raise RuntimeError(
            "Could not import GLiNER2 training APIs. "
            "Please ensure you installed a recent gliner2 (>=1.2.x).\n"
            f"Original import error: {e}"
        )

    base_model = train_cfg.get("base_model", "fastino/gliner2-base-v1")
    model = GLiNER2.from_pretrained(base_model)

    def row_to_example(row: Dict[str, Any]) -> InputExample:
        out = row.get("output", {})
        ents = out.get("entities", {}) or {}
        # Filter entities to our chosen label list (important when using pii_short etc)
        ents = {k: v for k, v in ents.items() if k in labels}
        kwargs = {"text": row["input"], "entities": ents}
        if include_desc:
            # For each example, pass the *same* description dict (fine, small)
            kwargs["entity_descriptions"] = labels_or_desc
        if include_classification:
            kwargs["classifications"] = out.get("classifications", [])
        try:
            return InputExample(**kwargs)
        except TypeError:
            # older InputExample may not support classifications
            kwargs.pop("classifications", None)
            return InputExample(**kwargs)

    train_ex = [row_to_example(r) for r in train_rows]
    val_ex = [row_to_example(r) for r in val_rows]

    train_data = TrainingDataset(train_ex)
    val_data = TrainingDataset(val_ex)

    # Training config
    # (field names follow GLiNER2 documentation examples)
    tcfg = TrainingConfig(
        output_dir=str(model_dir),
        num_epochs=int(train_cfg.get("num_epochs", 1)),
        batch_size=int(train_cfg.get("batch_size", 8)),
        encoder_lr=float(train_cfg.get("encoder_lr", 5e-5)),
        task_lr=float(train_cfg.get("task_lr", 1e-4)),
        warmup_steps=int(train_cfg.get("warmup_steps", 500)),
        eval_steps=int(train_cfg.get("eval_steps", 1000)),
        save_steps=int(train_cfg.get("save_steps", 1000)),
        use_lora=bool(train_cfg.get("use_lora", False)),
        lora_r=int(train_cfg.get("lora_r", 16)),
        lora_alpha=int(train_cfg.get("lora_alpha", 32)),
        lora_dropout=float(train_cfg.get("lora_dropout", 0.1)),
        save_adapter_only=bool(train_cfg.get("save_adapter_only", False)),
    )

    trainer = GLiNER2Trainer(model, tcfg)

    t0 = time.time()
    trainer.train(train_data=train_data, val_data=val_data)
    train_seconds = time.time() - t0

    # basic logging
    summary = {
        "train_seconds": train_seconds,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "base_model": base_model,
        "use_lora": bool(train_cfg.get("use_lora", False)),
        "label_set": label_set,
        "include_descriptions": include_desc,
        "include_classification": include_classification,
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    if use_wandb:
        import wandb
        wandb.log(summary)
        wandb.finish()

    print(f"[train_gliner2] Done. Model saved to: {model_dir}")
    print(f"[train_gliner2] Summary: {summary}")


if __name__ == "__main__":
    main()
