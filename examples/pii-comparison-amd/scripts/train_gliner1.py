#!/usr/bin/env python3
"""
Train GLiNER (v1).

Uses the official Trainer/DataCollator APIs documented by Knowledgator.

Recommended to launch with accelerate for multi-GPU:
  accelerate launch scripts/train_gliner1.py --config configs/instance1_gliner1_short.yaml
"""

import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from scripts.utils import build_argparser, load_config_with_overrides
from scripts.plugins import get_labels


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
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("train", {})
    wandb_cfg = cfg.get("wandb", {})

    run_name = exp.get("name", "instance_gliner1")
    out_root = Path(runtime.get("output_root", "./")).expanduser().resolve()
    run_dir = out_root / "runs" / run_name
    model_dir = run_dir / "model"
    run_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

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

    # Load prepared gliner1 data
    prepared_root = Path(data_cfg.get("prepared_root", out_root / "data")).expanduser()
    train_path = prepared_root / "gliner1" / "all" / "train.jsonl"
    val_path = prepared_root / "gliner1" / "all" / "val.jsonl"

    if not train_path.exists():
        raise FileNotFoundError(f"Missing prepared data: {train_path}. Run scripts/prepare_data.py first.")

    from datasets import load_dataset
    ds_train = load_dataset("json", data_files=str(train_path), split="train")
    ds_val = load_dataset("json", data_files=str(val_path), split="train")

    include_neg = bool(train_cfg.get("include_negatives", True))
    if not include_neg:
        ds_train = ds_train.filter(lambda x: not x.get("is_negative", False))
        ds_val = ds_val.filter(lambda x: not x.get("is_negative", False))

    label_set = train_cfg.get("label_set", "pii_all")
    labels = set(get_labels(label_set, extra_labels=train_cfg.get("extra_labels", None)))

    def filter_labels(example):
        ner = example.get("ner", []) or []
        ner_f = [span for span in ner if span[2] in labels]
        example["ner"] = ner_f
        return example

    ds_train = ds_train.map(filter_labels)
    ds_val = ds_val.map(filter_labels)

    # Load model/tokenizer
    from transformers import AutoTokenizer
    from gliner import GLiNER
    from gliner.training import Trainer, TrainingArguments
    from gliner.data_processing.collator import DataCollator

    base_model = model_cfg.get("base_model", "knowledgator/gliner-multitask-v1.0")
    model = GLiNER.from_pretrained(base_model)
    tokenizer = AutoTokenizer.from_pretrained(model.config.model_name)

    # Optional config overrides (best-effort)
    for k in ["max_width", "max_len", "span_mode"]:
        if k in model_cfg and model_cfg[k] is not None:
            try:
                setattr(model.config, k, model_cfg[k])
            except Exception:
                pass
            try:
                if hasattr(model, "data_processor"):
                    setattr(model.data_processor, k, model_cfg[k])
            except Exception:
                pass

    # Data collator (prepares labels etc.)
    data_collator = DataCollator(
        config=model.config,
        data_processor=model.data_processor,
        prepare_labels=True
    )

    # Training arguments
    precision = train_cfg.get("precision", "bf16")  # bf16|fp16|fp32
    bf16 = precision == "bf16"
    fp16 = precision == "fp16"

    report_to = "wandb" if use_wandb else "none"

    training_args = TrainingArguments(
        output_dir=str(model_dir),
        per_device_train_batch_size=int(train_cfg.get("batch_size", 4)),
        per_device_eval_batch_size=int(train_cfg.get("eval_batch_size", train_cfg.get("batch_size", 4))),
        num_train_epochs=float(train_cfg.get("num_epochs", 1)),
        learning_rate=float(train_cfg.get("learning_rate", 5e-5)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
        gradient_accumulation_steps=int(train_cfg.get("grad_accum", 1)),
        evaluation_strategy=train_cfg.get("evaluation_strategy", "steps"),
        eval_steps=int(train_cfg.get("eval_steps", 2000)),
        save_steps=int(train_cfg.get("save_steps", 2000)),
        save_total_limit=int(train_cfg.get("save_total_limit", 2)),
        logging_steps=int(train_cfg.get("logging_steps", 100)),
        report_to=report_to,
        bf16=bf16,
        fp16=fp16,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_train,
        eval_dataset=ds_val,
        tokenizer=tokenizer,
        data_collator=data_collator
    )

    t0 = time.time()
    trainer.train()
    train_seconds = time.time() - t0

    summary = {
        "train_seconds": train_seconds,
        "n_train": len(ds_train),
        "n_val": len(ds_val),
        "base_model": base_model,
        "label_set": label_set,
        "precision": precision,
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    if use_wandb:
        import wandb
        wandb.log(summary)
        wandb.finish()

    print(f"[train_gliner1] Done. Model saved to: {model_dir}")
    print(f"[train_gliner1] Summary: {summary}")


if __name__ == "__main__":
    main()
