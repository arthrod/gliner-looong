# Modal Training for GLiNER

Serverless GPU training on [Modal](https://modal.com) for both GLiNER v1 and GLiNER2. Runs on B200 GPUs with LoRA, wandb logging, and automatic HF Hub push. Data lives on Modal volumes — no local GPU needed.

## What's here

| File | Purpose |
|------|---------|
| `modal_upload_to_hf.py` | Upload all checkpoints from Modal volume to HuggingFace repos |
| `pre_long_span_finetuning/modal_finetune.py` | GLiNER2 LoRA finetuning (high-rank r=32, B200 GPU) |
| `pre_long_span_finetuning/modal_finetune_gliner1_pii.py` | GLiNER v1 (nvidia/gliner-PII) LoRA finetuning on Brazilian PII |

## Prerequisites

```bash
pip install modal
modal setup  # authenticate
```

You'll need Modal secrets configured:
- `wandb-secret` — with `WANDB_API_KEY`
- `hf-secret` — with `HF_TOKEN`

## Quick start

### GLiNER2 finetuning

```bash
# Test run (200 steps, 2K samples)
modal run examples/modal-training/pre_long_span_finetuning/modal_finetune.py \
    --data-version all_entities --data-suffix _2k

# Full training (detached)
modal run --detach examples/modal-training/pre_long_span_finetuning/modal_finetune.py \
    --max-steps -1 --num-epochs 2 --data-version all_entities
```

### GLiNER v1 (nvidia/gliner-PII) finetuning

```bash
# Test run
modal run examples/modal-training/pre_long_span_finetuning/modal_finetune_gliner1_pii.py \
    --data-version all_entities --data-suffix _2k --max-steps 100

# Full training
modal run --detach examples/modal-training/pre_long_span_finetuning/modal_finetune_gliner1_pii.py \
    --data-version all_entities --num-epochs 2
```

### Upload checkpoints to HuggingFace

```bash
modal run examples/modal-training/modal_upload_to_hf.py
```

Scans the `gliner2-checkpoints` volume and uploads each experiment to `arthrod/pii-{experiment_name}` as a private HF model repo.

## Architecture

Both scripts use Modal volumes for persistent storage:
- `gliner2-model-cache` — cached base models from HuggingFace
- `gliner2-data-cache` — pre-validated JSONL training data
- `gliner2-checkpoints` — training outputs and checkpoints

The GLiNER v1 script converts GLiNER2-format JSONL to GLiNER v1 format on-the-fly (whitespace tokenization + token span mapping).

## Key differences: v1 vs v2

| | GLiNER v1 (nvidia/gliner-PII) | GLiNER2 (fastino/gliner2-multi-v1) |
|---|---|---|
| Backbone | deberta-v3-large (~430M) | Varies |
| max_width | 12 tokens (baked in weights) | Flexible |
| max_len | 384 tokens (baked in weights) | Flexible |
| LoRA targets | query_proj, key_proj, value_proj, dense | encoder, span_rep, classifier, count_embed, count_pred |
| Descriptions | Ignored (label names only) | Supported (label -> description dicts) |
| Default batch | 32 | 48 |

## Notes

- The v1 script is marked **EXPERIMENTAL** — nvidia/gliner-PII was trained on English; Portuguese adaptation is unverified.
- Both scripts auto-retry on failure (`MAX_RETRIES=2`) and log GPU memory utilization to wandb.
- Checkpoints are committed to the Modal volume after training, so they survive container shutdown.
