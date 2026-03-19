"""GLiNER2 High-Rank LoRA Finetuning on Modal (B200 GPU)
=====================================================

Deploys the GLiNER2 PII finetuning pipeline on Modal with a B200 GPU.
Data is loaded from pre-validated JSONL files on a Modal volume.

Usage (200-step test with 2K samples):
    modal run scripts/modal_finetune.py --data-version all_entities --data-suffix _2k

Full training:
    modal run scripts/modal_finetune.py --max-steps -1 --num-epochs 2 --data-version all_entities
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, cast

import modal

# ---------------------------------------------------------------------------
# Modal App
# ---------------------------------------------------------------------------
app = modal.App('gliner2-pii-finetune')

# ---------------------------------------------------------------------------
# Container Image
# ---------------------------------------------------------------------------
# Use the official NVIDIA CUDA devel image for full toolkit compatibility.
# This ensures torch, safetensors, and other CUDA-dependent libs find all
# system-level CUDA components (nvcc, cuDNN, etc.) correctly.

CUDA_VERSION = '12.8.1'
CUDA_FLAVOR = 'devel'
CUDA_OS = 'ubuntu24.04'
CUDA_TAG = f'{CUDA_VERSION}-{CUDA_FLAVOR}-{CUDA_OS}'

train_image = (
    modal.Image.from_registry(f'nvidia/cuda:{CUDA_TAG}', add_python='3.12')
    .entrypoint([])  # remove verbose NVIDIA base image logging
    .apt_install('git')
    .pip_install(
        'torch>=2.6.0',
        'transformers>=4.48.0',
        'accelerate>=1.2.0',
        'datasets>=3.2.0',
        'safetensors>=0.5.0',
        'gliner>=0.2.25',
        'gliner2>=1.2.4',
        'peft>=0.14.0',
        'pyyaml>=6.0',
        'rapidfuzz>=3.0',
        'scikit-learn>=1.3',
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
    from collections import Counter, defaultdict
    from pathlib import Path

    import torch
    import wandb

# ---------------------------------------------------------------------------
# Volumes
# ---------------------------------------------------------------------------
model_cache_vol = modal.Volume.from_name('gliner2-model-cache', create_if_missing=True)
data_cache_vol = modal.Volume.from_name('gliner2-data-cache', create_if_missing=True)
checkpoint_vol = modal.Volume.from_name('gliner2-checkpoints', create_if_missing=True)

# ---------------------------------------------------------------------------
# GPU + Timeout
# ---------------------------------------------------------------------------
GPU_TYPE = 'B200'
TIMEOUT_HOURS = 8
MAX_RETRIES = 2

# ---------------------------------------------------------------------------
# Label / Description Registry (inlined from scripts/plugins.py)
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

DEFAULT_DESCRIPTIONS = {
    'name': 'Given name or first name of a person (not surname).',
    'middle_name': 'Middle name of a person.',
    'surnames': 'Family names of a person.',
    'email': 'Email address.',
    'phone': 'Telephone number (any common formatting).',
    'street': 'Street name for a postal address.',
    'building_number': 'Building / house number in an address.',
    'neighborhood': 'Neighborhood, district, or locality within a city.',
    'city_name': 'City name.',
    'state_abbr': "State/region abbreviation attached to a city (e.g., 'SP', 'RJ').",
    'state': 'State or region name.',
    'cep': 'Brazilian postal code (CEP).',
    'cpf': 'Brazilian tax ID number (CPF).',
    'rg': 'Brazilian identity number (RG).',
    'pis': 'Brazilian PIS/PASEP number.',
    'cnpj': 'Brazilian company registry number (CNPJ).',
    'cei': 'Brazilian CEI identifier.',
    'birthdate': 'Date of birth.',
    'creditcard': 'Credit card number.',
    'race_or_ethnicity': 'Race or ethnicity description (often a long phrase).',
    'religious_conviction': 'Religious belief or conviction (often a sentence/paragraph).',
    'political_opinion': 'Political opinions, alignment, or affiliation (often long free-form).',
    'organization_affiliation': 'Membership/affiliation with organizations, unions, parties, etc. (often long free-form).',
    'medical_data': 'Medical history, diagnosis, prescriptions, or health information (often long).',
    'sexual_data': 'Sexual orientation/behavioral information or related sensitive content (often long).',
}


# ---------------------------------------------------------------------------
# Training Config dataclass
# ---------------------------------------------------------------------------
@dataclass
class FinetuneConfig:
    # Model
    base_model: str = 'fastino/gliner2-multi-v1'

    # Data (pre-validated JSONL on volume)
    data_version: str = 'all_entities'  # "all_entities" or "working_entities"
    data_suffix: str = ''  # e.g. "_2k" for train_2k.jsonl / val_2k.jsonl
    label_set: str = 'pii_all'
    include_descriptions: bool = True
    include_negatives: bool = True
    max_val_examples: int = 0  # 0 = use all val data
    num_dataloader_workers: int = 20  # CPU workers for DataLoader

    # Eval metrics
    eval_threshold: float = 0.5
    eval_batch_size: int = 56

    # LoRA (high-rank)
    use_lora: bool = True
    lora_r: int = 32
    lora_alpha: float = 64.0
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: ['encoder', 'span_rep', 'classifier', 'count_embed', 'count_pred']
    )
    save_adapter_only: bool = True

    # Training hyperparams
    num_epochs: int = 2
    max_steps: int = -1  # -1 for full epochs
    batch_size: int = 48
    encoder_lr: float = 5e-5
    task_lr: float = 1e-3
    warmup_steps: int = 0  # 0 → use warmup_ratio instead
    warmup_ratio: float = 0.05
    eval_steps: int = 1000
    save_total_limit: int = 10
    gradient_accumulation_steps: int = 1
    scheduler_type: str = 'cosine'
    bf16: bool = True
    fp16: bool = False
    logging_steps: int = 10
    seed: int = 42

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
# COMPUTE METRICS (entity-level P/R/F1, inlined for Modal)
# ========================================================================


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * p * r) / (p + r) if (p + r) > 0 else 0.0
    return {'precision': p, 'recall': r, 'f1': f1}


def _normalise(s):
    return ' '.join(s.split()).casefold()


def _make_compute_metrics(entity_types, threshold=0.5, eval_batch_size=32, max_eval_samples=None):
    """Factory returning compute_metrics(model, eval_dataset) -> dict."""

    def compute_metrics(model, eval_dataset):
        data = eval_dataset.data
        if max_eval_samples and max_eval_samples > 0:
            data = data[:max_eval_samples]
        if not data:
            return {'f1': 0.0, 'precision': 0.0, 'recall': 0.0}

        texts = [r['input'] for r in data]
        gold_list = [{k: v for k, v in r.get('output', {}).get('entities', {}).items() if v} for r in data]

        was_training = model.training
        model.eval()
        with torch.no_grad():
            try:
                results = model.batch_extract_entities(
                    texts, entity_types, batch_size=eval_batch_size, threshold=threshold
                )
            except Exception as e:
                print(f'[metrics] batch_extract_entities failed: {e}')
                if was_training:
                    model.train()
                return {'f1': 0.0, 'precision': 0.0, 'recall': 0.0}
        if was_training:
            model.train()

        total_tp = total_fp = total_fn = 0
        per_label_agg = defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0})

        for gold_ents, pred_raw in zip(gold_list, results):
            pred_ents = pred_raw.get('entities', {}) if isinstance(pred_raw, dict) else {}
            for etype in set(gold_ents) | set(pred_ents):
                g = Counter(_normalise(m) for m in gold_ents.get(etype, []) if m)
                p = Counter(_normalise(m) for m in pred_ents.get(etype, []) if m)
                lab_tp = sum((g & p).values())
                lab_fp = sum((p - g).values())
                lab_fn = sum((g - p).values())
                total_tp += lab_tp
                total_fp += lab_fp
                total_fn += lab_fn
                per_label_agg[etype]['tp'] += lab_tp
                per_label_agg[etype]['fp'] += lab_fp
                per_label_agg[etype]['fn'] += lab_fn

        micro = _prf(total_tp, total_fp, total_fn)
        out = {'f1': micro['f1'], 'precision': micro['precision'], 'recall': micro['recall']}
        for lab, c in sorted(per_label_agg.items()):
            lm = _prf(c['tp'], c['fp'], c['fn'])
            out[f'f1_{lab}'] = lm['f1']
        print(
            f'[metrics] P={micro["precision"]:.3f} R={micro["recall"]:.3f} F1={micro["f1"]:.3f} (gold={total_tp + total_fn} pred={total_tp + total_fp})'
        )
        return out

    return compute_metrics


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
    """Run GLiNER2 high-rank LoRA finetuning on a B200 GPU."""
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

    # Save resolved config
    (checkpoint_root / 'config.json').write_text(json.dumps(asdict(config), ensure_ascii=False, indent=2))

    # -- W&B ---------------------------------------------------------------
    model_short = config.base_model.split('/')[-1]
    if config.enable_wandb and os.environ.get('WANDB_API_KEY'):
        wandb.init(
            project=config.wandb_project,
            name=config.experiment_name,
            config=asdict(config),
            tags=[model_short, config.data_version, f'lora-r{config.lora_r}', f'bs{config.batch_size}', 'pii-br'],
            notes=(
                f'GLiNER2 LoRA fine-tune for Brazilian PII detection. '
                f'Model: {config.base_model}, Data: {config.data_version}{config.data_suffix}, '
                f'LoRA r={config.lora_r} alpha={config.lora_alpha}, '
                f'batch_size={config.batch_size}, epochs={config.num_epochs}, '
                f'warmup_ratio={config.warmup_ratio}, eval_steps={config.eval_steps}'
            ),
            group=model_short,
        )

    # -- Load pre-validated data from volume ---------------------------------
    data_dir = data_root / 'gliner2' / config.data_version
    train_path = data_dir / f'train{config.data_suffix}.jsonl'
    val_path = data_dir / f'val{config.data_suffix}.jsonl'

    if not train_path.exists():
        raise FileNotFoundError(f'Missing training data: {train_path}. Upload to Modal volume first.')
    if not val_path.exists():
        raise FileNotFoundError(f'Missing val data: {val_path}. Upload to Modal volume first.')

    print(f'[step] Loading data from {data_dir} (suffix={config.data_suffix!r})...')
    train_rows = list(_iter_jsonl(train_path))
    val_rows = list(_iter_jsonl(val_path))
    if config.max_val_examples > 0 and len(val_rows) > config.max_val_examples:
        val_rows = val_rows[: config.max_val_examples]

    if not config.include_negatives:
        train_rows = [r for r in train_rows if not r.get('is_negative', False)]
        val_rows = [r for r in val_rows if not r.get('is_negative', False)]

    print(f'[data] Train: {len(train_rows):,}  Val: {len(val_rows):,}')

    # -- Labels + descriptions ---------------------------------------------
    labels = LABEL_SETS.get(config.label_set, LABEL_SETS['pii_all'])
    if config.include_descriptions:
        labels_or_desc = {lab: DEFAULT_DESCRIPTIONS.get(lab, f"Entity of type '{lab}'.") for lab in labels}
    else:
        labels_or_desc = labels

    # -- Import GLiNER2 ----------------------------------------------------
    from gliner2 import GLiNER2
    from gliner2.training.data import InputExample, TrainingDataset
    from gliner2.training.trainer import GLiNER2Trainer, TrainingConfig

    # -- Load model --------------------------------------------------------
    print(f'[step] Loading base model: {config.base_model}')
    os.environ['HF_HOME'] = '/model_cache'
    model = GLiNER2.from_pretrained(config.base_model)

    # -- Build InputExample objects ----------------------------------------
    def row_to_example(row: dict[str, Any]) -> InputExample:
        out = row.get('output', {})
        raw_ents = out.get('entities', {}) or {}
        ents: dict[str, list[str]] = {}
        if isinstance(raw_ents, dict):
            for k, v in raw_ents.items():
                if k in labels and isinstance(v, list):
                    ents[str(k)] = [str(item) for item in v if isinstance(item, str)]
        kwargs: dict[str, Any] = {'text': str(row.get('input', '')), 'entities': ents}
        if config.include_descriptions:
            kwargs['entity_descriptions'] = labels_or_desc
        try:
            return InputExample(**cast('Any', kwargs))
        except TypeError:
            kwargs.pop('entity_descriptions', None)
            return InputExample(**cast('Any', kwargs))

    print('[step] Building InputExample objects...')
    train_ex = [row_to_example(r) for r in train_rows]
    val_ex = [row_to_example(r) for r in val_rows]

    train_data = TrainingDataset(train_ex)
    val_data = TrainingDataset(val_ex)

    # -- Compute warmup_steps from warmup_ratio (warmup_ratio deprecated in transformers v5.2)
    total_steps_est = len(train_rows) // config.batch_size * config.num_epochs
    effective_max = config.max_steps if config.max_steps > 0 else total_steps_est
    computed_warmup_steps = (
        config.warmup_steps if config.warmup_steps > 0 else max(1, int(config.warmup_ratio * effective_max))
    )
    print(
        f'[step] Computed warmup_steps={computed_warmup_steps} (total_steps_est={total_steps_est}, effective_max={effective_max})'
    )

    # -- TrainingConfig ----------------------------------------------------
    tcfg = TrainingConfig(
        output_dir=str(model_dir),
        experiment_name=config.experiment_name,
        num_epochs=config.num_epochs,
        max_steps=config.max_steps,
        batch_size=config.batch_size,
        encoder_lr=config.encoder_lr,
        task_lr=config.task_lr,
        warmup_steps=computed_warmup_steps,
        eval_steps=config.eval_steps,
        save_total_limit=config.save_total_limit,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        scheduler_type=config.scheduler_type,
        bf16=config.bf16,
        fp16=config.fp16,
        logging_steps=config.logging_steps,
        seed=config.seed,
        num_workers=config.num_dataloader_workers,
        # LoRA
        use_lora=config.use_lora,
        lora_r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        lora_target_modules=config.lora_target_modules,
        save_adapter_only=config.save_adapter_only,
        # Metrics: best checkpoint by F1
        metric_for_best='f1',
        greater_is_better=True,
        # W&B – let trainer log train/eval metrics (incl. our custom P/R/F1)
        report_to_wandb=True,  # trainer calls wandb.init() which returns existing run
        wandb_project=config.wandb_project,
        wandb_run_name=config.experiment_name,
    )

    # -- compute_metrics ---------------------------------------------------
    compute_fn = _make_compute_metrics(
        entity_types=labels_or_desc,
        threshold=config.eval_threshold,
        eval_batch_size=config.eval_batch_size,
        max_eval_samples=config.max_val_examples if config.max_val_examples > 0 else None,
    )
    print(f'[step] compute_metrics enabled: threshold={config.eval_threshold}, eval_batch={config.eval_batch_size}')

    # -- Train -------------------------------------------------------------
    print('[step] Initializing trainer...')
    trainer = GLiNER2Trainer(model, tcfg, compute_metrics=compute_fn)

    print(f'[step] Starting training (max_steps={config.max_steps}, epochs={config.num_epochs})...')
    t0 = time.time()
    result = trainer.train(train_data=train_data, eval_data=val_data)
    elapsed = time.time() - t0

    print(f'[done] Training finished in {elapsed:.0f}s')
    print(f'[done] Steps: {result.get("total_steps", "?")}')

    # -- Memory report -----------------------------------------------------
    mem_alloc = 0.0
    mem_reserved = 0.0
    if torch.cuda.is_available():
        mem_alloc = torch.cuda.max_memory_allocated() / 1e9
        mem_reserved = torch.cuda.max_memory_reserved() / 1e9
        print(f'[gpu] Peak memory allocated: {mem_alloc:.2f} GB')
        print(f'[gpu] Peak memory reserved:  {mem_reserved:.2f} GB')
        print(f'[gpu] VRAM total:            {vram_gb:.1f} GB')
        print(f'[gpu] VRAM utilization:      {mem_alloc / vram_gb * 100:.1f}%')

        if config.enable_wandb and wandb.run:
            wandb.log({
                'gpu/peak_allocated_gb': mem_alloc,
                'gpu/peak_reserved_gb': mem_reserved,
                'gpu/vram_total_gb': vram_gb,
                'gpu/vram_utilization_pct': mem_alloc / vram_gb * 100,
                'train_seconds': elapsed,
            })

    # -- Save checkpoint to volume -----------------------------------------
    checkpoint_vol.commit()

    # -- Push to HuggingFace -----------------------------------------------
    hf_token = os.environ.get('HF_TOKEN')
    if config.hf_push and hf_token:
        hf_repo = f'{config.hf_repo_prefix}/{config.experiment_name}'
        print(f'[hf] Pushing to {hf_repo} (private)...')
        try:
            model.push_to_hub(hf_repo, token=hf_token, private=True)
            print(f'[hf] Pushed: https://huggingface.co/{hf_repo}')
        except Exception as e:
            print(f'[hf] Push failed: {e}')

    # -- W&B finish --------------------------------------------------------
    if config.enable_wandb and wandb.run:
        wandb.finish()

    # -- Summary -----------------------------------------------------------
    summary = {
        'experiment_name': config.experiment_name,
        'train_seconds': elapsed,
        'n_train': len(train_rows),
        'n_val': len(val_rows),
        'base_model': config.base_model,
        'lora_r': config.lora_r,
        'lora_alpha': config.lora_alpha,
        'task_lr': config.task_lr,
        'max_steps': config.max_steps,
        'peak_vram_gb': mem_alloc if torch.cuda.is_available() else None,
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
    base_model: str = 'fastino/gliner2-multi-v1',
    # Data
    data_version: str = 'all_entities',
    data_suffix: str = '',
    label_set: str = 'pii_all',
    include_descriptions: bool = True,
    include_negatives: bool = True,
    max_val_examples: int = 0,
    num_dataloader_workers: int = 20,
    # Eval
    eval_threshold: float = 0.5,
    eval_batch_size: int = 56,
    # LoRA (high-rank defaults)
    lora_r: int = 32,
    lora_alpha: float = 64.0,
    lora_dropout: float = 0.05,
    save_adapter_only: bool = True,
    # Training
    num_epochs: int = 2,
    max_steps: int = -1,
    batch_size: int = 48,
    encoder_lr: float = 5e-5,
    task_lr: float = 1e-3,
    warmup_steps: int = 0,
    warmup_ratio: float = 0.05,
    eval_steps: int = 1000,
    save_total_limit: int = 10,
    gradient_accumulation_steps: int = 1,
    scheduler_type: str = 'cosine',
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
        include_descriptions=include_descriptions,
        include_negatives=include_negatives,
        max_val_examples=max_val_examples,
        num_dataloader_workers=num_dataloader_workers,
        eval_threshold=eval_threshold,
        eval_batch_size=eval_batch_size,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        save_adapter_only=save_adapter_only,
        num_epochs=num_epochs,
        max_steps=max_steps,
        batch_size=batch_size,
        encoder_lr=encoder_lr,
        task_lr=task_lr,
        warmup_steps=warmup_steps,
        warmup_ratio=warmup_ratio,
        eval_steps=eval_steps,
        save_total_limit=save_total_limit,
        gradient_accumulation_steps=gradient_accumulation_steps,
        scheduler_type=scheduler_type,
        logging_steps=logging_steps,
        seed=seed,
        enable_wandb=not disable_wandb,
        wandb_project=wandb_project,
        hf_push=hf_push,
        experiment_name=experiment_name,
    )

    print(f'Experiment:     {config.experiment_name}')
    print(f'Model:          {config.base_model}')
    print(f'Data:           {config.data_version}{config.data_suffix}')
    print(f'LoRA:           r={config.lora_r}, alpha={config.lora_alpha}, dropout={config.lora_dropout}')
    print(f'Task LR:        {config.task_lr}')
    print(f'Batch size:     {config.batch_size}')
    print(f'Max steps:      {config.max_steps} (-1 = full epochs)')
    print(f'Epochs:         {config.num_epochs}')
    print(f'Workers:        {config.num_dataloader_workers}')
    print(f'GPU:            {GPU_TYPE}')
    print(f'W&B:            {"enabled" if config.enable_wandb else "disabled"}')
    print()

    experiment_name = finetune.remote(config)
    print(f'\nTraining complete: {experiment_name}')
