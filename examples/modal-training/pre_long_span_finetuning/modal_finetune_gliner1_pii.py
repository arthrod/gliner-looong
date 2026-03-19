"""EXPERIMENTAL: Fine-tune nvidia/gliner-PII (GLiNER v1) on Brazilian PII data
============================================================================

This is a GLiNER v1 model (deberta-v3-large + span extraction).
Data is converted from GLiNER2 JSONL format to GLiNER v1 format on-the-fly.

KNOWN RISKS:
- Model was trained on English PII; Portuguese fine-tuning is unverified
- max_width=12 baked in model weights: entity spans > 12 tokens are IGNORED
- max_len=384 baked in model weights: texts are truncated to 384 tokens
- DO NOT override max_width/max_len/span_mode — causes RuntimeError
- Token boundary alignment: some mentions may not map to whitespace tokens
- LoRA on GLiNER v1 has been tested before but nvidia/gliner-PII is untested
- The model uses deberta-v3-large (~430M params) — larger than ModernBERT

Usage (test run):
    modal run scripts/modal_finetune_gliner1_pii.py --data-version all_entities --data-suffix _2k --max-steps 100

Full training:
    modal run --detach scripts/modal_finetune_gliner1_pii.py --data-version all_entities --num-epochs 2
"""

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, cast

import modal

# ---------------------------------------------------------------------------
# Modal App — unique name for concurrent runs
# ---------------------------------------------------------------------------
app = modal.App('gliner1-pii-finetune')

# ---------------------------------------------------------------------------
# Container Image
# ---------------------------------------------------------------------------
CUDA_VERSION = '12.8.1'
CUDA_FLAVOR = 'devel'
CUDA_OS = 'ubuntu24.04'
CUDA_TAG = f'{CUDA_VERSION}-{CUDA_FLAVOR}-{CUDA_OS}'

train_image = (
    modal.Image.from_registry(f'nvidia/cuda:{CUDA_TAG}', add_python='3.12')
    .entrypoint([])
    .apt_install('git')
    .pip_install(
        'torch>=2.6.0',
        'transformers>=4.48.0',
        'accelerate>=1.2.0',
        'gliner>=0.2.25',
        'peft>=0.14.0',
        'wandb>=0.19.0',
        'tqdm>=4.66',
        'hf-transfer>=0.1.8',
        'huggingface_hub[hf_xet]>=0.27.0',
    )
    .env({'HF_HUB_ENABLE_HF_TRANSFER': '1', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'})
)

with train_image.imports():
    import json
    import os
    import time
    from collections import Counter
    from pathlib import Path

    import torch
    import wandb

# ---------------------------------------------------------------------------
# Volumes (shared with GLiNER2 runs)
# ---------------------------------------------------------------------------
model_cache_vol = modal.Volume.from_name('gliner2-model-cache', create_if_missing=True)
data_cache_vol = modal.Volume.from_name('gliner2-data-cache', create_if_missing=True)
checkpoint_vol = modal.Volume.from_name('gliner2-checkpoints', create_if_missing=True)

# ---------------------------------------------------------------------------
# GPU + Timeout
# ---------------------------------------------------------------------------
GPU_TYPE = 'B200'
TIMEOUT_HOURS = 10
MAX_RETRIES = 2

# ---------------------------------------------------------------------------
# Entity labels (same as GLiNER2 pipeline — used for NER span filtering)
# ---------------------------------------------------------------------------
LABEL_SETS = {
    'pii_short': [
        'name',
        'middle_name',
        'surnames',
        'email',
        'phone',
        'street',
        'building_number',
        'neighborhood',
        'city_name',
        'state_abbr',
        'state',
        'cep',
        'cpf',
        'rg',
        'pis',
        'cnpj',
        'cei',
        'birthdate',
        'creditcard',
    ],
    'pii_long': [
        'race_or_ethnicity',
        'religious_conviction',
        'political_opinion',
        'organization_affiliation',
        'medical_data',
        'sexual_data',
    ],
}
LABEL_SETS['pii_all'] = sorted(set(LABEL_SETS['pii_short'] + LABEL_SETS['pii_long']))


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class FinetuneConfig:
    # Model
    base_model: str = 'nvidia/gliner-PII'

    # Data (GLiNER2 JSONL on volume — converted to GLiNER1 format on-the-fly)
    data_version: str = 'all_entities'
    data_suffix: str = ''
    label_set: str = 'pii_all'
    include_negatives: bool = True
    max_val_examples: int = 0  # 0 = use all
    num_dataloader_workers: int = 8

    # LoRA
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1

    # Training
    num_epochs: int = 2
    max_steps: int = -1  # -1 = full epochs
    batch_size: int = 32  # conservative for deberta-v3-large + max_len=384
    eval_batch_size: int = 32
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    eval_steps: int = 1000
    save_total_limit: int = 10
    gradient_accumulation_steps: int = 1
    logging_steps: int = 10
    seed: int = 42
    bf16: bool = True

    # W&B
    enable_wandb: bool = True
    wandb_project: str = 'pii-gliner'

    # HF push
    hf_push: bool = True
    hf_repo_prefix: str = 'arthrod'

    experiment_name: str | None = None

    def __post_init__(self):
        if self.experiment_name is None:
            ts = datetime.now().strftime('%Y%m%d-%H%M%S')
            model_short = self.base_model.split('/')[-1]
            data_short = self.data_version.replace('_entities', '')
            self.experiment_name = f'{model_short}-{data_short}-lora-r{self.lora_r}-{ts}'


# ========================================================================
# DATA CONVERSION: GLiNER2 JSONL → GLiNER v1 format
# ========================================================================


def _gliner2_to_gliner1(row: dict[str, Any], labels_set: set[str]) -> dict[str, Any] | None:
    """Convert a GLiNER2 JSONL row to GLiNER v1 format.

    GLiNER2 format:
        {"input": "text", "output": {"entities": {"name": ["João"], ...}}}

    GLiNER v1 format:
        {"tokenized_text": ["João", ...], "ner": [[0, 0, "name"], ...]}

    Returns: dict with tokenized_text, ner, text, or None if conversion fails.
    """
    text = row.get('input', '')
    if not text or not text.strip():
        return None
    text = text.strip()

    entities = row.get('output', {}).get('entities', {}) or {}
    entities = {k: v for k, v in entities.items() if k in labels_set and v}

    # Tokenize by whitespace (matches GLiNER v1 words_splitter_type=whitespace)
    tokens = text.split()
    if not tokens:
        return None

    # Build char offset for each token
    offsets = []
    pos = 0
    for tok in tokens:
        # Skip whitespace
        while pos < len(text) and text[pos] in (' ', '\t', '\n', '\r'):
            pos += 1
        offsets.append((pos, pos + len(tok)))
        pos += len(tok)

    lower_tokens = [t.casefold() for t in tokens]
    n_tokens = len(tokens)

    ner = []
    stats = {'matched': 0, 'failed': 0, 'skipped_width': 0}

    for label, mentions in entities.items():
        for mention in mentions:
            if not mention or not mention.strip():
                continue
            mention = mention.strip()

            # Strategy 1: Token subsequence matching (preferred — exact alignment)
            mention_toks = mention.split()
            if not mention_toks:
                continue
            lower_mention = [t.casefold() for t in mention_toks]
            m_len = len(mention_toks)

            found = False
            for i in range(n_tokens - m_len + 1):
                if lower_tokens[i : i + m_len] == lower_mention:
                    # GLiNER v1 uses inclusive end index
                    end_idx = i + m_len - 1
                    # max_width=12 check: model ignores spans > max_width tokens
                    if m_len > 12:
                        stats['skipped_width'] += 1
                    else:
                        ner.append([i, end_idx, label])
                        stats['matched'] += 1
                    found = True
                    break  # first match only

            if found:
                continue

            # Strategy 2: Character-level fallback (for punctuation boundary cases)
            m_start = text.casefold().find(mention.casefold())
            if m_start == -1:
                stats['failed'] += 1
                continue
            m_end = m_start + len(mention)

            # Map char span to token indices
            start_tok = None
            end_tok = None
            for i, (cs, ce) in enumerate(offsets):
                if start_tok is None and cs <= m_start < ce:
                    start_tok = i
                if cs < m_end <= ce:
                    end_tok = i

            if start_tok is not None and end_tok is not None:
                span_width = end_tok - start_tok + 1
                if span_width > 12:
                    stats['skipped_width'] += 1
                else:
                    ner.append([start_tok, end_tok, label])
                    stats['matched'] += 1
            else:
                stats['failed'] += 1

    return {
        'tokenized_text': tokens,
        'ner': ner,
        'text': text,
        'is_negative': row.get('is_negative', False),
        '_conv_stats': stats,
    }


# ========================================================================
# TRAINING (Modal remote function)
# ========================================================================


def _iter_jsonl(path: Path):
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


@app.function(
    image=train_image,
    gpu=GPU_TYPE,
    cpu=40.0,
    memory=204800,  # 200 GB RAM
    volumes={'/model_cache': model_cache_vol, '/data_cache': data_cache_vol, '/checkpoints': checkpoint_vol},
    secrets=[modal.Secret.from_name('wandb-secret'), modal.Secret.from_name('hf-secret')],
    timeout=TIMEOUT_HOURS * 60 * 60,
    retries=modal.Retries(initial_delay=0.0, max_retries=MAX_RETRIES),
)
def finetune(config: FinetuneConfig):
    """Run GLiNER v1 (nvidia/gliner-PII) fine-tuning on B200."""
    print('=' * 70)
    print('[EXPERIMENTAL] GLiNER v1 fine-tuning — nvidia/gliner-PII')
    print('=' * 70)
    print('[WARN] This is an EXPERIMENTAL pipeline. Known risks:')
    print('  - Model trained on English PII; Portuguese adaptation unverified')
    print('  - max_width=12, max_len=384 are baked in model weights')
    print('  - Token boundary alignment may drop some mentions')
    print('=' * 70)

    # -- GPU info ----------------------------------------------------------
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f'[gpu] {gpu_name}, VRAM: {vram_gb:.1f} GB')
    else:
        raise RuntimeError('No CUDA device found')

    # -- Paths -------------------------------------------------------------
    data_root = Path('/data_cache/data')
    assert config.experiment_name is not None
    checkpoint_root = Path('/checkpoints') / config.experiment_name
    model_dir = checkpoint_root / 'model'
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    (checkpoint_root / 'config.json').write_text(json.dumps(asdict(config), ensure_ascii=False, indent=2))

    # -- W&B ---------------------------------------------------------------
    model_short = config.base_model.split('/')[-1]
    data_short = config.data_version.replace('_entities', '')
    if config.enable_wandb and os.environ.get('WANDB_API_KEY'):
        wandb.init(
            project=config.wandb_project,
            name=config.experiment_name,
            config=asdict(config),
            tags=[
                model_short,
                config.data_version,
                f'lora-r{config.lora_r}',
                f'bs{config.batch_size}',
                'pii-br',
                'gliner-v1',
                'experimental',
            ],
            notes=(
                f'[EXPERIMENTAL] GLiNER v1 LoRA fine-tune for Brazilian PII detection. '
                f'Model: {config.base_model} (deberta-v3-large, span extraction). '
                f'Data: {config.data_version}{config.data_suffix}. '
                f'LoRA r={config.lora_r}, alpha={config.lora_alpha}. '
                f'RISKS: English→Portuguese adaptation, max_width=12, max_len=384.'
            ),
            group='gliner-v1-experimental',
        )

    # -- Load GLiNER2-format data and convert to GLiNER v1 -----------------
    data_dir = data_root / 'gliner2' / config.data_version
    train_path = data_dir / f'train{config.data_suffix}.jsonl'
    val_path = data_dir / f'val{config.data_suffix}.jsonl'

    if not train_path.exists():
        raise FileNotFoundError(f'Missing training data: {train_path}')
    if not val_path.exists():
        raise FileNotFoundError(f'Missing val data: {val_path}')

    labels_set = set(LABEL_SETS.get(config.label_set, LABEL_SETS['pii_all']))

    print(f'[step] Loading GLiNER2 data from {data_dir} (suffix={config.data_suffix!r})...')
    print('[step] Converting to GLiNER v1 format on-the-fly...')

    agg_stats = Counter()

    def convert_rows(path: Path, name: str, max_rows: int = 0) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for row in _iter_jsonl(path):
            converted = _gliner2_to_gliner1(row, labels_set)
            if converted is None:
                agg_stats['skipped_empty'] += 1
                continue
            stats = converted.pop('_conv_stats', {})
            if not isinstance(stats, dict):
                stats = {}
            agg_stats[f'{name}_matched'] += stats.get('matched', 0)
            agg_stats[f'{name}_failed'] += stats.get('failed', 0)
            agg_stats[f'{name}_skipped_width'] += stats.get('skipped_width', 0)

            if not config.include_negatives and converted.get('is_negative', False):
                continue
            rows.append(converted)
        if max_rows > 0 and len(rows) > max_rows:
            rows = rows[:max_rows]
        return rows

    train_rows = convert_rows(train_path, 'train')
    val_rows = convert_rows(val_path, 'val', max_rows=max(0, config.max_val_examples))

    print(f'[data] Train: {len(train_rows):,}  Val: {len(val_rows):,}')
    print(f'[data] Conversion stats: {dict(agg_stats)}')

    # Quick sanity check: show a sample
    if train_rows:
        sample = train_rows[0]
        print(f'[data] Sample: tokens={len(sample["tokenized_text"])}, ner_spans={len(sample["ner"])}')
        if sample['ner']:
            s = sample['ner'][0]
            print(f'[data]   e.g. tokens[{s[0]}:{s[1]}] = {sample["tokenized_text"][s[0] : s[1] + 1]} → {s[2]}')

    # -- ListDataset (PyArrow can't handle mixed-type ner arrays) ----------
    class ListDataset(torch.utils.data.Dataset[dict[str, Any]]):
        def __init__(self, rows: list[dict[str, Any]]):
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: Any) -> dict[str, Any]:
            return self.rows[index]

    ds_train = ListDataset(train_rows)
    ds_val = ListDataset(val_rows)

    # -- Load model --------------------------------------------------------
    from gliner import GLiNER
    from gliner.training import Trainer, TrainingArguments
    from transformers import AutoTokenizer, PreTrainedTokenizerBase, TrainerCallback

    os.environ['HF_HOME'] = '/model_cache'

    print(f'[step] Loading model: {config.base_model}')
    model: Any = GLiNER.from_pretrained(config.base_model)

    # Log baked-in config (DO NOT override these!)
    print(
        f'[model] max_width={getattr(model.config, "max_width", "?")}, '
        f'max_len={getattr(model.config, "max_len", "?")}, '
        f'span_mode={getattr(model.config, "span_mode", "?")}, '
        f'model_name={getattr(model.config, "model_name", "?")}'
    )

    tokenizer = cast('PreTrainedTokenizerBase', AutoTokenizer.from_pretrained(model.config.model_name))

    device = torch.device('cuda')
    model = model.to(device)

    # -- Data collator (uses model's own class) ----------------------------
    data_collator = model.data_collator_class(
        config=model.config, data_processor=model.data_processor, prepare_labels=True
    )

    # -- LoRA --------------------------------------------------------------
    if config.use_lora:
        from peft import LoraConfig, get_peft_model

        lora_config = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=['query_proj', 'key_proj', 'value_proj', 'dense'],
            bias='none',
        )
        print(f'[step] Applying LoRA (r={config.lora_r}, alpha={config.lora_alpha})')
        print('[step] Target modules: query_proj, key_proj, value_proj, dense')
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    # -- W&B callback: log metrics + GPU stats -----------------------------
    class WandbMetricsCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not config.enable_wandb or logs is None or not wandb.run:
                return
            metrics = {}
            for k in ['loss', 'eval_loss', 'learning_rate', 'grad_norm', 'epoch']:
                if k in logs:
                    prefix = 'eval/' if k.startswith('eval_') else 'train/'
                    metrics[f'{prefix}{k}'] = logs[k]
            if torch.cuda.is_available():
                metrics['gpu/memory_allocated_gb'] = torch.cuda.memory_allocated() / 1e9
                metrics['gpu/max_memory_allocated_gb'] = torch.cuda.max_memory_allocated() / 1e9
            metrics['train/global_step'] = state.global_step
            wandb.log(metrics, step=state.global_step)

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if not config.enable_wandb or metrics is None or not wandb.run:
                return
            eval_metrics = {f'eval/{k}': v for k, v in metrics.items()}
            wandb.log(eval_metrics, step=state.global_step)

    # -- Training arguments ------------------------------------------------
    total_steps_est = len(train_rows) // config.batch_size * config.num_epochs
    effective_max = config.max_steps if config.max_steps > 0 else total_steps_est
    warmup_steps = max(1, int(config.warmup_ratio * effective_max))

    training_args = TrainingArguments(
        output_dir=str(model_dir),
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        num_train_epochs=config.num_epochs,
        max_steps=config.max_steps if config.max_steps > 0 else -1,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_steps=warmup_steps,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        eval_strategy='steps',
        eval_steps=config.eval_steps,
        save_steps=config.eval_steps,
        save_total_limit=config.save_total_limit,
        logging_steps=config.logging_steps,
        logging_first_step=True,
        report_to='wandb' if config.enable_wandb else 'none',
        bf16=config.bf16,
        seed=config.seed,
    )

    # -- Train -------------------------------------------------------------
    print('[step] Initializing Trainer...')
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_train,
        eval_dataset=ds_val,
        processing_class=tokenizer,
        data_collator=data_collator,
        callbacks=[WandbMetricsCallback()],
    )

    print(f'[step] Starting training (max_steps={config.max_steps}, epochs={config.num_epochs})...')
    t0 = time.time()
    trainer.train()
    elapsed = time.time() - t0

    print(f'[done] Training finished in {elapsed:.0f}s ({elapsed / 3600:.1f}h)')

    # -- Memory report -----------------------------------------------------
    mem_alloc = 0.0
    if torch.cuda.is_available():
        mem_alloc = torch.cuda.max_memory_allocated() / 1e9
        mem_reserved = torch.cuda.max_memory_reserved() / 1e9
        print(f'[gpu] Peak memory allocated: {mem_alloc:.2f} GB')
        print(f'[gpu] Peak memory reserved:  {mem_reserved:.2f} GB')
        print(f'[gpu] VRAM utilization:      {mem_alloc / vram_gb * 100:.1f}%')

        if config.enable_wandb and wandb.run:
            wandb.log({
                'gpu/peak_allocated_gb': mem_alloc,
                'gpu/peak_reserved_gb': mem_reserved,
                'gpu/vram_total_gb': vram_gb,
                'gpu/vram_utilization_pct': mem_alloc / vram_gb * 100,
                'train_seconds': elapsed,
            })

    # -- Save model --------------------------------------------------------
    print(f'[step] Saving model to {model_dir}...')
    if config.use_lora:
        model = model.merge_and_unload()
    model.save_pretrained(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))
    checkpoint_vol.commit()

    # -- Push to HuggingFace -----------------------------------------------
    hf_token = os.environ.get('HF_TOKEN')
    if config.hf_push and hf_token:
        hf_repo = f'{config.hf_repo_prefix}/{config.experiment_name}'
        print(f'[hf] Pushing to {hf_repo} (private)...')
        try:
            model.push_to_hub(hf_repo, token=hf_token, private=True)
            tokenizer.push_to_hub(hf_repo, token=hf_token, private=True)
            print(f'[hf] Pushed: https://huggingface.co/{hf_repo}')
        except Exception as e:
            print(f'[hf] Push failed: {e}')

    # -- W&B finish --------------------------------------------------------
    if config.enable_wandb and wandb.run:
        wandb.finish()

    # -- Summary -----------------------------------------------------------
    summary = {
        'experiment_name': config.experiment_name,
        'model_type': 'gliner-v1',
        'status': 'EXPERIMENTAL',
        'train_seconds': elapsed,
        'n_train': len(train_rows),
        'n_val': len(val_rows),
        'base_model': config.base_model,
        'lora_r': config.lora_r,
        'conversion_stats': dict(agg_stats),
        'peak_vram_gb': mem_alloc,
    }
    (checkpoint_root / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    checkpoint_vol.commit()

    print(f'[done] Summary: {json.dumps(summary, indent=2)}')
    return config.experiment_name


# ========================================================================
# LOCAL ENTRYPOINT (CLI)
# ========================================================================


@app.local_entrypoint()
def main(
    # Model
    base_model: str = 'nvidia/gliner-PII',
    # Data
    data_version: str = 'all_entities',
    data_suffix: str = '',
    label_set: str = 'pii_all',
    include_negatives: bool = True,
    max_val_examples: int = 0,
    num_dataloader_workers: int = 8,
    # LoRA
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.1,
    # Training
    num_epochs: int = 2,
    max_steps: int = -1,
    batch_size: int = 32,
    eval_batch_size: int = 32,
    learning_rate: float = 5e-5,
    warmup_ratio: float = 0.05,
    eval_steps: int = 1000,
    save_total_limit: int = 10,
    logging_steps: int = 10,
    seed: int = 42,
    # W&B
    disable_wandb: bool = False,
    wandb_project: str = 'pii-gliner',
    # HF push
    hf_push: bool = True,
    # Experiment
    experiment_name: str | None = None,
):
    config = FinetuneConfig(
        base_model=base_model,
        data_version=data_version,
        data_suffix=data_suffix,
        label_set=label_set,
        include_negatives=include_negatives,
        max_val_examples=max_val_examples,
        num_dataloader_workers=num_dataloader_workers,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        num_epochs=num_epochs,
        max_steps=max_steps,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        eval_steps=eval_steps,
        save_total_limit=save_total_limit,
        logging_steps=logging_steps,
        seed=seed,
        enable_wandb=not disable_wandb,
        wandb_project=wandb_project,
        hf_push=hf_push,
        experiment_name=experiment_name,
    )

    print('=' * 70)
    print('[EXPERIMENTAL] GLiNER v1 Fine-tuning Pipeline')
    print('=' * 70)
    print(f'Experiment:     {config.experiment_name}')
    print(f'Model:          {config.base_model}')
    print(f'Data:           {config.data_version}{config.data_suffix}')
    print(f'LoRA:           r={config.lora_r}, alpha={config.lora_alpha}')
    print(f'LR:             {config.learning_rate}')
    print(f'Batch size:     {config.batch_size}')
    print(f'Max steps:      {config.max_steps} (-1 = full epochs)')
    print(f'Epochs:         {config.num_epochs}')
    print(f'GPU:            {GPU_TYPE}')
    print(f'W&B:            {"enabled" if config.enable_wandb else "disabled"}')
    print()

    experiment_name = finetune.remote(config)
    print(f'\nTraining complete: {experiment_name}')
