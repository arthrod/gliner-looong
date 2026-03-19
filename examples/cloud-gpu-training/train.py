import argparse
import json
import threading
import torch
from pathlib import Path
from unittest.mock import patch

from gliner import GLiNER
from gliner.utils import load_config_as_namespace, namespace_to_dict
from huggingface_hub import HfApi
from transformers import TrainerCallback


def apply_lora(model, lora_cfg: dict):
    """Apply LoRA adapter to the GLiNER backbone in-place via PEFT.

    Wraps model.model.token_rep_layer.bert_layer.model (the HF PreTrainedModel)
    with a PEFT LoRA adapter.  Works with stock pip gliner — no source mods needed.
    """
    from peft import TaskType, LoraConfig, get_peft_model

    task_map = {
        "TOKEN_CLS": TaskType.TOKEN_CLS,
        "SEQ_CLS": TaskType.SEQ_CLS,
        "CAUSAL_LM": TaskType.CAUSAL_LM,
        "SEQ_2_SEQ_LM": TaskType.SEQ_2_SEQ_LM,
    }
    task_type = task_map.get(lora_cfg.get("task_type", "TOKEN_CLS"), TaskType.TOKEN_CLS)

    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg.get("bias", "none"),
        target_modules=lora_cfg["target_modules"],
        task_type=task_type,
        modules_to_save=lora_cfg.get("modules_to_save"),
    )

    backbone = model.model.token_rep_layer.bert_layer.model
    model.model.token_rep_layer.bert_layer.model = get_peft_model(backbone, peft_config)

    # Print trainable param stats
    trainable, total = 0, 0
    for p in model.parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    pct = 100 * trainable / total if total > 0 else 0
    print(f"  [LoRA] Applied (r={lora_cfg['r']}, alpha={lora_cfg['lora_alpha']}, "
          f"targets={lora_cfg['target_modules']})")
    print(f"  [LoRA] Trainable: {trainable:,} / {total:,} params ({pct:.2f}%)")


class HubUploadCallback(TrainerCallback):
    """Fire-and-forget upload of each checkpoint to HF Hub in a background thread.
    Waits for all pending uploads on training end so process exit doesn't kill them."""

    def __init__(self, repo_id: str, private: bool = True):
        self.repo_id = repo_id
        self.api = HfApi()
        self._pending: list[threading.Thread] = []
        self.api.create_repo(repo_id=self.repo_id, repo_type="model", private=private, exist_ok=True)
        print(f"  [HubUpload] repo ready: {self.repo_id}")

    def on_save(self, args, state, control, **kwargs):
        ckpt_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if not ckpt_dir.exists():
            return
        t = threading.Thread(
            target=self._upload,
            args=(str(ckpt_dir), f"checkpoint-{state.global_step}"),
        )
        t.start()
        self._pending.append(t)
        print(f"  [HubUpload] uploading checkpoint-{state.global_step} in background...")

    def on_train_end(self, args, state, control, **kwargs):
        alive = [t for t in self._pending if t.is_alive()]
        if alive:
            print(f"  [HubUpload] waiting for {len(alive)} pending upload(s)...")
            for t in alive:
                t.join()
            print("  [HubUpload] all uploads done.")

    def _upload(self, local_dir: str, path_in_repo: str):
        import time
        for attempt in range(5):
            try:
                self.api.upload_folder(
                    repo_id=self.repo_id,
                    folder_path=local_dir,
                    path_in_repo=path_in_repo,
                    repo_type="model",
                )
                print(f"  [HubUpload] ✓ {path_in_repo} uploaded to {self.repo_id}")
                return
            except Exception as e:
                if "412" in str(e) and attempt < 4:
                    wait = 2 ** attempt
                    print(f"  [HubUpload] conflict on {path_in_repo}, retrying in {wait}s...")
                    time.sleep(wait)
                else:
                    print(f"  [HubUpload] ✗ upload failed for {path_in_repo}: {e}")


class NERMetricsCallback(TrainerCallback):
    """Runs the model's own evaluate() at every eval step and logs P/R/F1."""

    def __init__(self, gliner_model, eval_data, eval_batch_size=8, threshold=0.5):
        self.gliner_model = gliner_model
        self.eval_data = eval_data
        self.eval_batch_size = eval_batch_size
        self.threshold = threshold

    def on_evaluate(self, args, state, control, **kwargs):
        self.gliner_model.eval()
        try:
            out_str, f1 = self.gliner_model.evaluate(
                self.eval_data,
                flat_ner=True,
                threshold=self.threshold,
                batch_size=self.eval_batch_size,
            )
            parts = out_str.strip().split("\t")
            precision = float(parts[0].split(":")[1].strip().rstrip("%")) / 100
            recall = float(parts[1].split(":")[1].strip().rstrip("%")) / 100
            f1_val = float(parts[2].split(":")[1].strip().rstrip("%")) / 100
        except Exception as e:
            print(f"  [NER Eval] step={state.global_step}  decode error ({e}), reporting zeros")
            precision, recall, f1_val = 0.0, 0.0, 0.0
            out_str = "P: 0.00%\tR: 0.00%\tF1: 0.00%"

        metrics = {
            "eval_ner_precision": precision,
            "eval_ner_recall": recall,
            "eval_ner_f1": f1_val,
        }

        try:
            import wandb
            if wandb.run is not None:
                wandb.log(metrics, step=state.global_step)
        except ImportError:
            pass

        if state.is_world_process_zero:
            print(f"  [NER Eval] step={state.global_step}  {out_str.strip()}")

        state.log_history.append({
            "step": state.global_step,
            "epoch": state.epoch,
            **metrics,
        })


def load_json_data(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_latest_checkpoint(output_dir: str):
    output_path = Path(output_dir)
    if not output_path.exists():
        return None
    checkpoints = sorted(output_path.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return str(checkpoints[-1]) if checkpoints else None


def build_model(model_cfg: dict, train_cfg: dict):
    prev_path = train_cfg.get("prev_path")
    if prev_path and str(prev_path).lower() not in ("none", "null", ""):
        print(f"Loading pretrained model from: {prev_path}")
        return GLiNER.from_pretrained(prev_path)
    print("Initializing model from config...")
    return GLiNER.from_config(model_cfg)


def train_with_callbacks(model, callbacks, resume_from_checkpoint, **kwargs):
    """Call model.train_model() but inject callbacks and resume_from_checkpoint
    into the Trainer, working with stock pip-installed gliner."""
    from gliner.training.trainer import Trainer as GLiNERTrainer

    _orig_init = GLiNERTrainer.__init__

    def _patched_init(self_trainer, *args, **tkwargs):
        _orig_init(self_trainer, *args, **tkwargs)
        for cb in callbacks:
            self_trainer.add_callback(cb)

    _orig_train = GLiNERTrainer.train

    def _patched_train(self_trainer, *args, **tkwargs):
        if resume_from_checkpoint and "resume_from_checkpoint" not in tkwargs:
            tkwargs["resume_from_checkpoint"] = resume_from_checkpoint
        return _orig_train(self_trainer, *args, **tkwargs)

    with patch.object(GLiNERTrainer, "__init__", _patched_init), \
         patch.object(GLiNERTrainer, "train", _patched_train):
        return model.train_model(**kwargs)


def main(cfg_path: str, resume: bool = False, hub_repo_id: str = None):
    cfg = load_config_as_namespace(cfg_path)
    model_cfg = namespace_to_dict(cfg.model)
    train_cfg = namespace_to_dict(cfg.training)

    output_dir = str(Path(cfg.data.root_dir))
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Load datasets
    print(f"Loading training data from: {cfg.data.train_data}")
    train_dataset = load_json_data(cfg.data.train_data)
    print(f"Training samples: {len(train_dataset)}")

    eval_dataset = None
    eval_data_raw = None
    if hasattr(cfg.data, "val_data_dir") and cfg.data.val_data_dir.lower() not in ("none", "null", ""):
        print(f"Loading validation data from: {cfg.data.val_data_dir}")
        eval_data_raw = load_json_data(cfg.data.val_data_dir)
        eval_dataset = eval_data_raw
        print(f"Validation samples: {len(eval_dataset)}")

    # LoRA config
    lora_enabled = False
    lora_cfg = None
    if hasattr(cfg, "lora"):
        lora_cfg = namespace_to_dict(cfg.lora) if not isinstance(cfg.lora, dict) else cfg.lora
        lora_enabled = lora_cfg.get("enabled", False)
    if lora_enabled:
        print(f"LoRA mode enabled (r={lora_cfg['r']}, alpha={lora_cfg['lora_alpha']})")

    # Detect resume checkpoint
    resume_from_checkpoint = None
    if resume:
        resume_from_checkpoint = find_latest_checkpoint(output_dir)
        if resume_from_checkpoint:
            print(f"Will resume from checkpoint: {resume_from_checkpoint}")
        else:
            print("No checkpoint found, starting from scratch.")

    # Build model
    if resume_from_checkpoint and not lora_enabled:
        # Full finetune resume: load directly from checkpoint
        print(f"Loading model weights from checkpoint: {resume_from_checkpoint}")
        model = GLiNER.from_pretrained(resume_from_checkpoint).to(dtype=torch.float32)
    else:
        model = build_model(model_cfg, train_cfg).to(dtype=torch.float32)

    if lora_enabled:
        apply_lora(model, lora_cfg)
        # For LoRA resume: load checkpoint weights into model.model (inner wrapper).
        # GLiNER saves state dict without "model." prefix, which matches model.model's keys.
        # The Trainer's resume won't load weights correctly due to prefix mismatch,
        # so we load them manually here and let Trainer only restore optimizer/scheduler/step.
        if resume_from_checkpoint:
            ckpt_path = Path(resume_from_checkpoint) / "pytorch_model.bin"
            if ckpt_path.exists():
                ckpt_state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                missing, unexpected = model.model.load_state_dict(ckpt_state, strict=False)
                print(f"  [LoRA Resume] Loaded checkpoint weights "
                      f"(missing={len(missing)}, unexpected={len(unexpected)})")

    print(f"Model type: {model.__class__.__name__}")

    # Config
    freeze_components = train_cfg.get("freeze_components", None)
    if freeze_components:
        print(f"Freezing components: {freeze_components}")

    eval_batch_size = (
        train_cfg.get("eval_batch_size")
        or getattr(cfg.training, "eval_batch_size", None)
        or cfg.training.train_batch_size
    )
    logging_steps = (
        train_cfg.get("logging_steps") or getattr(cfg.training, "logging_steps", None) or cfg.training.eval_every
    )
    label_smoothing = float(getattr(cfg.training, "label_smoothing", 0))

    # Build callbacks
    callbacks = []
    effective_hub_repo = hub_repo_id or getattr(cfg.training, "hub_repo_id", None)
    if effective_hub_repo:
        callbacks.append(HubUploadCallback(repo_id=effective_hub_repo, private=True))
    if eval_data_raw is not None:
        callbacks.append(NERMetricsCallback(
            gliner_model=model,
            eval_data=eval_data_raw,
            eval_batch_size=eval_batch_size,
            threshold=float(getattr(cfg.training, "eval_threshold", 0.5)),
        ))

    # Train — inject callbacks/resume via monkey-patch (works with stock gliner)
    print("\nStarting training...")
    train_kwargs = dict(
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        output_dir=output_dir,
        freeze_components=freeze_components,
        # Schedule
        max_steps=cfg.training.num_steps,
        lr_scheduler_type=cfg.training.scheduler_type,
        warmup_ratio=cfg.training.warmup_ratio,
        # Batch & optimization
        per_device_train_batch_size=cfg.training.train_batch_size,
        per_device_eval_batch_size=eval_batch_size,
        learning_rate=float(cfg.training.lr_encoder),
        others_lr=float(cfg.training.lr_others),
        weight_decay=float(cfg.training.weight_decay_encoder),
        others_weight_decay=float(cfg.training.weight_decay_other),
        max_grad_norm=float(cfg.training.max_grad_norm),
        # Loss
        focal_loss_alpha=float(cfg.training.loss_alpha),
        focal_loss_gamma=float(cfg.training.loss_gamma),
        focal_loss_prob_margin=float(getattr(cfg.training, "loss_prob_margin", 0.0)),
        loss_reduction=cfg.training.loss_reduction,
        negatives=float(cfg.training.negatives),
        masking=cfg.training.masking,
        label_smoothing=label_smoothing,
        # Logging & saving
        save_steps=cfg.training.eval_every,
        logging_steps=logging_steps,
        save_total_limit=cfg.training.save_total_limit,
        # Eval
        eval_strategy="steps",
        eval_steps=cfg.training.eval_every,
        eval_on_start=True,
        # Dtype
        bf16=getattr(cfg.training, "bf16", False),
        # Reporting
        report_to=getattr(cfg.training, "report_to", "none"),
        run_name=getattr(cfg.training, "run_name", None),
        # CPU fallback
        use_cpu=getattr(cfg.training, "use_cpu", False),
        # Dataloader
        dataloader_num_workers=int(getattr(cfg.training, "dataloader_num_workers", 0)),
    )

    train_with_callbacks(model, callbacks, resume_from_checkpoint, **train_kwargs)

    print(f"\n✓ Training complete! Model saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GLiNER model")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config file (YAML or JSON)")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
    parser.add_argument("--hub_repo_id", type=str, default=None, help="HF Hub repo to upload checkpoints (e.g. arthrod/gliner-token-tiny-test)")
    args = parser.parse_args()
    main(args.config, resume=args.resume, hub_repo_id=args.hub_repo_id)
