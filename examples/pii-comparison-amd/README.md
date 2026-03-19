# PII Extraction: GLiNER v1 vs GLiNER2 Comparison

Config-driven experiment harness for comparing GLiNER v1 and GLiNER2 on long-span NER / PII extraction tasks. Designed to run on AMD ROCm GPUs (MI200/MI300) and NVIDIA CUDA alike.

Built around the dataset: `arthrod/amd-pii-generator-dataprivateDataset` (Hugging Face).

## Setup: PyTorch on AMD ROCm (the hard part)

Getting the right PyTorch for AMD GPUs used to be painful (`--extra-index-url` wheels, version mismatches, ROCm driver compatibility). We use **uv** to handle this automatically.

### One-liner setup

```bash
bash run.sh help
```

That's it. `run.sh` installs uv, creates a venv, and syncs all dependencies with the correct PyTorch backend for your GPU. It auto-detects whether you have CUDA, ROCm, or neither.

### How it works

The `pyproject.toml` has:

```toml
[tool.uv]
torch-backend = "auto"
```

When you run `uv sync --torch-backend auto`, uv:
1. Detects your GPU driver (NVIDIA CUDA, AMD ROCm, or CPU-only)
2. Resolves the matching PyTorch wheel from the correct index
3. Installs everything in one shot — no `--extra-index-url` needed

### Force a specific backend

If auto-detection gets it wrong (common in containers or remote boxes):

```bash
# AMD MI200/MI300 with ROCm 6.2
TORCH_BACKEND=rocm6.2 bash run.sh prepare --config configs/instance1_gliner1_short.yaml

# NVIDIA with CUDA 12.4
TORCH_BACKEND=cu124 bash run.sh train-v1 --config configs/instance1_gliner1_short.yaml

# CPU only (slow, but works for testing)
TORCH_BACKEND=cpu bash run.sh evaluate --preset nvidia-pii --test-data test.jsonl
```

### Manual setup (without run.sh)

```bash
pip install uv
uv venv .venv
source .venv/bin/activate

# Auto-detect
uv sync --torch-backend auto

# Or force ROCm
uv sync --torch-backend rocm6.2

# Verify
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## What's here

| File | Purpose |
|------|---------|
| `pyproject.toml` | Dependencies with `[tool.uv] torch-backend = "auto"` |
| `run.sh` | Bootstrap + dispatch: handles uv, venv, torch detection, then runs scripts |
| `scripts/prepare_data.py` | Downloads HF dataset, produces canonical JSONL + GLiNER v1/v2 splits |
| `scripts/train_gliner1.py` | Trains GLiNER v1 via official Trainer/DataCollator APIs |
| `scripts/train_gliner2.py` | Trains GLiNER2 with LoRA support via TrainingConfig |
| `scripts/evaluate.py` | Inference + metrics (strict/overlap/fuzzy/text-exact), per-label breakdown |
| `scripts/baseline.py` | Zero-shot baseline: nvidia-pii, urchade-pii, gliner2-multi with threshold sweeps |
| `scripts/metrics.py` | Span matching: strict, IoU overlap, text-exact, text-fuzzy (RapidFuzz) |
| `scripts/plugins.py` | Label sets, descriptions, normalizers — swap experiments without rewriting scripts |
| `scripts/utils.py` | Config loading, JSONL IO, deterministic hash splits |
| `scripts/normalize_dataset.py` | Normalize raw JSONL (lowercase keys, rename fields, remove empties) |
| `configs/` | Four experiment instances + default eval config |

## Quick start

```bash
# 1. Prepare datasets
bash run.sh prepare --config configs/instance4_gliner2_lora_multitask.yaml

# 2. Train GLiNER v1
bash run.sh train-v1 --config configs/instance1_gliner1_short.yaml

# 3. Train GLiNER2 with LoRA
bash run.sh train-v2 --config configs/instance4_gliner2_lora_multitask.yaml

# 4. Evaluate
bash run.sh evaluate --config configs/instance4_gliner2_lora_multitask.yaml \
    --checkpoint runs/instance4_gliner2_lora_multitask/model

# 5. Zero-shot baselines
bash run.sh baseline --config configs/instance1_gliner1_short.yaml
```

The baseline runs three experiments:
- **A.** Default descriptions, all models
- **B.** Improved descriptions (GLiNER2 only)
- **C.** Threshold sweep (GLiNER v1 models, 0.1-0.7)

## AMD ROCm tips

Tested on **AMD Instinct MI300X** (192GB VRAM) on DigitalOcean devcloud with ROCm.

### Flash Attention on AMD

The key config for AMD performance is `_attn_implementation: "flash_attention_2"` in your YAML config. This uses the HuggingFace transformers native flash attention backend via the `flash-attn` package, which supports both CUDA and ROCm.

```yaml
model:
  _attn_implementation: "flash_attention_2"  # critical for AMD MI300X performance
```

Both `flash-attn` and `flashdeberta` are included in `pyproject.toml` (Linux-only). For DeBERTa-based GLiNER models, FlashDeBERTa's triton kernels handle the disentangled attention — you'll see it auto-tuning in the logs:

```
flashdeberta/ops/flash_attention.py: INFO: Fixed-length backward config -> BLOCK_M=64, BLOCK_N=32, stages=1, warps=4
```

These triton parameters are configurable via env vars (set in `run.sh`). You **must set all 4 forward vars together AND all 4 backward vars together** — partial sets are ignored and auto-tuning runs instead.

| Pass | Env var | MI300X value | Valid range |
|---|---|---|---|
| Forward | `FLASHDEBERTA_FWD_BLOCK_M` | 128 | {32, 64, 128} |
| Forward | `FLASHDEBERTA_FWD_BLOCK_N` | 64 | {32, 64, 128} |
| Forward | `FLASHDEBERTA_FWD_NUM_STAGES` | 1 | {1, 2, 3, 4} |
| Forward | `FLASHDEBERTA_FWD_NUM_WARPS` | 8 | {4, 8} |
| Backward | `FLASHDEBERTA_BWD_BLOCK_M` | 64 | {32, 64, 128} |
| Backward | `FLASHDEBERTA_BWD_BLOCK_N` | 32 | {32, 64, 128} |
| Backward | `FLASHDEBERTA_BWD_NUM_STAGES` | 1 | {1, 2, 3, 4} |
| Backward | `FLASHDEBERTA_BWD_NUM_WARPS` | 4 | {4, 8} |

**Why this matters on AMD:** FlashDeBERTa's auto-tuner calls `torch.cuda.get_device_capability()` which returns NVIDIA compute capabilities. On ROCm this returns different values (e.g. `(9, 4)` for MI300X), so the auto-tuner picks wrong defaults or crashes. Setting the env vars explicitly bypasses auto-tuning entirely.

First run may be slow while triton compiles — subsequent runs use cached kernels.

> **Note:** FlashDeBERTa has zero AMD/ROCm issues or documentation upstream ([Knowledgator/FlashDeBERTa](https://github.com/Knowledgator/FlashDeBERTa)). It works on ROCm because Triton supports it, but the tuning code is NVIDIA-only. Consider filing an issue upstream.

### flash-attn on ROCm

For the `flash-attn` package (used by `_attn_implementation: "flash_attention_2"` in HuggingFace transformers), use AMD's fork instead of the main repo:

```bash
# AMD's official fork — supports MI200x, MI250x, MI300x, MI355x
pip install git+https://github.com/ROCm/flash-attention.git

# For MI300X specifically, you may need:
GPU_ARCHS="gfx942" pip install git+https://github.com/ROCm/flash-attention.git
```

The main Dao-AILab/flash-attention repo has no native ROCm support. Known MI300X issues:
- Compilation fails with `getCurrentHIPStream` vs `getCurrentCUDAStream` errors ([#1269](https://github.com/Dao-AILab/flash-attention/issues/1269))
- ALiBi attention causes NaN ~90% of the time on the Triton backend ([#1591](https://github.com/Dao-AILab/flash-attention/issues/1591)) — use CK backend or disable ALiBi
- ROCm 6.3+ and PyTorch nightly recommended for best compatibility

### onnxruntime on ROCm

onnxruntime's `device_discovery.cc` fails to read `/sys/class/drm/cardN/device/vendor` for AMD GPUs and aborts GPU scanning entirely ([microsoft/onnxruntime#26763](https://github.com/microsoft/onnxruntime/issues/26763)). This causes noisy warnings and can interfere with GPU detection.

**For training:** onnxruntime is not needed at all — training is pure PyTorch. We removed the hard `import onnxruntime` from `gliner/model.py` (line 11) in this fork so the module loads without it. The conditional import on line 95 still works for ONNX inference when available.

**For ONNX inference on AMD:** The old `onnxruntime-rocm` package is stale (last release: Sep 2025). The ROCm ExecutionProvider was **deprecated in onnxruntime 1.23** and replaced by the **MIGraphX ExecutionProvider**:

```bash
# DON'T do this on AMD:
pip install gliner[gpu]          # pulls onnxruntime-gpu (CUDA-only)
pip install onnxruntime-rocm     # stale, deprecated ROCm EP

# DO this instead for ONNX inference on AMD:
pip install onnxruntime-migraphx  # MIGraphX EP, supports ROCm 5.2-7.2

# Or from AMD's repo (for exact ROCm version matching):
pip install https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/onnxruntime_migraphx-1.23.2-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
```

The `run.sh` sets `ORT_LOG_LEVEL=3` to suppress device discovery warnings if onnxruntime is installed.

### Sharing gliner-looong with collaborators

To share this repo (e.g. with the AMD team for ROCm testing):

**Option A: Push to GitHub (recommended)**
```bash
cd gliner-looong
git remote add origin https://github.com/arthrod/gliner-looong.git
git push -u origin main
```
Then share the GitHub link. Add collaborators via Settings > Collaborators.

**Option B: Push to HuggingFace as a gated model**
```python
from huggingface_hub import HfApi
api = HfApi()

# Create repo and push
api.create_repo("arthrod/gliner-looong", private=True, exist_ok=True)
api.upload_folder(folder_path=".", repo_id="arthrod/gliner-looong")

# Grant access to specific users (per-user, not per-org)
api.grant_access("arthrod/gliner-looong", user="their-hf-username")
```

AMD's HuggingFace org is [`AMD`](https://huggingface.co/AMD) (verified, 399 members). You need specific usernames — `grant_access` doesn't work with org names.

### Other AMD settings

- `bf16: true` — MI200/MI300 support bf16 natively. Fall back to `fp16` or `fp32` otherwise.
- `gradient_checkpointing: true` — recommended for large models on AMD.
- `accelerate` is the simplest multi-GPU launcher for both CUDA and ROCm.
- `dataloader_num_workers: 18` — MI300X boxes typically have 20 CPU cores.
- If you hit instability: try `fp32`, smaller batch size + higher gradient accumulation.
- ROCm 6.2+ recommended.

## Modal fallback

These scripts are self-contained. If your GPU setup has driver issues, run the same configs on [Modal](https://modal.com) (see `examples/modal-training/`). You only need to change:
- `runtime.output_root`
- `wandb.*` settings
- Dataset cache location via `HF_HOME`

## Experiment configs

| Config | Setup |
|--------|-------|
| `instance1_gliner1_short.yaml` | GLiNER v1, quick test run |
| `instance2_gliner1_long.yaml` | GLiNER v1, full training |
| `instance3_gliner2_full.yaml` | GLiNER2, full finetune |
| `instance4_gliner2_lora_multitask.yaml` | GLiNER2 + LoRA + multitask classification |
| `eval_default.yaml` | Default evaluation settings |
