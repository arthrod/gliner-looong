# Cloud GPU Training for GLiNER

Self-contained training harness for GLiNER token-level models. Supports full finetune and LoRA, with checkpoint resume, HF Hub uploads, and NER evaluation callbacks — all without modifying GLiNER source code.

## What's here

| File | Purpose |
|------|---------|
| `train.py` | Training script with LoRA support, HF Hub upload callback, NER metrics callback |
| `inference.py` | Multi-source model loader (local checkpoint, HF Hub root, HF Hub subfolder) |
| `run.sh` | Local runner: bootstraps uv/venv, trains, runs inference |
| `v.sh` | vast.ai runner: idempotent boot, SIGTERM-safe, auto-resume, downloads data from HF |
| `deploy_to_server.sh` | SCP deployment to any remote GPU box |
| `configs/` | YAML configs for different training setups |
| `data/sample_data.json` | 64 NER examples for smoke testing |

## Quick start

```bash
# Local smoke test (CPU, tiny model, 10 steps)
bash run.sh

# Full finetune only
bash run.sh train

# LoRA training
bash run.sh lora

# Inference from latest checkpoint or HF Hub
bash run.sh inference
```

## vast.ai / cloud GPU

```bash
export WANDB_API_KEY=...
export HF_TOKEN=...
bash v.sh
```

`v.sh` handles everything: installs deps with CUDA auto-detection, downloads training data from `arthrod/gliner1-merged-pii-european`, creates the HF model repo, and trains with auto-resume. Designed for interruptible instances — just re-run after any interruption.

## Deploy to remote server

```bash
bash deploy_to_server.sh user@gpu-box.example.com
bash deploy_to_server.sh user@host /opt/gliner 2222  # custom path and port
```

## Key features

- **No GLiNER source modifications** — works with stock `pip install gliner`
- **LoRA via PEFT** — monkey-patches the backbone, configurable via YAML
- **HF Hub uploads** — fire-and-forget background uploads of every checkpoint
- **NER evaluation** — runs `model.evaluate()` at every eval step, logs P/R/F1 to wandb
- **Checkpoint resume** — detects latest checkpoint and resumes training + optimizer state
- **wandb integration** — fixed run ID for metric continuity across interruptions

## Configs

- `config_token_tiny.yaml` — Tiny BERT, 10 steps, CPU. For testing the pipeline.
- `config_token_tiny_lora.yaml` — Same but with LoRA enabled (~8% trainable params).
- `config_mmbert_full.yaml` — mmBERT-base full finetune on PII data. Batch size 88 for A100 80GB.
