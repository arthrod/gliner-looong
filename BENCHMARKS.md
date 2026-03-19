# Token-Level GLiNER Model Benchmark

All scores are **mean F1 across 9 evaluation datasets**, using the same evaluation harness ([arthrod/gliner_review](https://github.com/arthrod/gliner_review)) with `threshold=0.5`.

## Evaluation datasets

| Dataset | Mean F1 (all models) |
|---|---|
| nvidia/Nemotron-PII | 0.476 |
| arthrod/gliner-canonical-ptbr-pii-v1 | 0.458 |
| base | 0.298 |
| urchade/synthetic-pii-ner-mistral-v1 | 0.217 |
| knowledgator/gliner-multilingual-synthetic | 0.196 |
| urchade/pile-mistral-v0.1 | 0.136 |
| urchade/pubmed-ner-mistral-v0.1 | 0.136 |
| Ihor/gliner-post-train | 0.135 |
| knowledgator/GLINER-multi-task-synthetic-data | 0.102 |

## Results: all token-level models ranked

Every publicly available GLiNER model using `span_mode: token_level`, plus arthrod's fine-tuned variants.

| Rank | Model | Weights | Backbone | max_width | Mean F1 |
|---|---|---|---|---|---|
| **1** | **arthrod/gliner-pii-mmbert-base-token-v1.0** | **1,280 MB** | **jhu-clsp/mmBERT-base** | **100** | **0.341** |
| **2** | **arthrod/gliner-lgpd-br-tokenlevel-lora-small-v1-15k-fixed** | **1,280 MB** | **microsoft/deberta-v3-large** | **100** | **0.319** |
| **3** | **arthrod/gliner-lgpd-br-tokenlevel-lora-small-v1** | **1,280 MB** | **microsoft/deberta-v3-large** | **100** | **0.318** |
| **4** | **arthrod/gliner-lgpd-br-tokenlevel-lora-small-v1-20k-fixed** | **1,280 MB** | **microsoft/deberta-v3-large** | **100** | **0.317** |
| 5 | arthrod/gliner-pii-large-full-v1 (cp-1000) | 1,761 MB | microsoft/deberta-v3-large | 100 | 0.301 |
| 6 | arthrod/gliner-pii-large-full-v1 | 1,761 MB | microsoft/deberta-v3-large | 100 | 0.285 |
| 7 | arthrod/gliner-pii-large-full-v1 (cp-8000) | 1,761 MB | microsoft/deberta-v3-large | 100 | 0.284 |
| 8 | arthrod/gliner-multitask-v1.0 | 3,637 MB | microsoft/deberta-v2-xlarge | 12 | 0.280 |
| 9 | knowledgator/gliner-pii-large-v1.0 | 1,761 MB | microsoft/deberta-v3-large | 100 | 0.268 |
| 10 | knowledgator/gliner-multitask-v1.0 | 3,637 MB | microsoft/deberta-v2-xlarge | 12 | 0.256 |
| 11 | Ihor/gliner-pii-small | — | microsoft/deberta-v3-small | 12 | 0.252 |
| 12 | knowledgator/gliner-pii-small-v1.0 | 326 MB | jhu-clsp/ettin-encoder-68m | 12 | 0.248 |
| 13 | knowledgator/gliner-multitask-large-v0.5 | 1,761 MB | microsoft/deberta-v3-large | 100 | 0.243 |
| 14 | knowledgator/gliner-linker-rerank-v1.0 | — | — | — | 0.217 |
| 15 | urchade/gliner_token_medium-v1 | 787 MB | microsoft/deberta-v3-base | 100 | 0.188 |
| 16 | knowledgator/gliner-linker-large-v1.0 | — | — | — | 0.118 |
| 17 | urchade/gliner_instruct-beta | 787 MB | microsoft/deberta-v3-base | 100 | 0.101 |
| 18 | knowledgator/gliner-linker-base-v1.0 | — | — | — | 0.088 |

## Not benchmarked (token-level models that exist but were not in this evaluation)

| Model | Weights | Backbone | max_width |
|---|---|---|---|
| knowledgator/gliner-pii-edge-v1.0 | 181 MB | jhu-clsp/ettin-encoder-32m | 12 |
| knowledgator/gliner-llama-multitask-1B-v1.0 | 4,239 MB | knowledgator/Llama-encoder-1.0B | 12 |
| Ihor/gliner-bi-multi | 2,354 MB | bigscience/mt0-large | 12 |

## Context: published scores vs cross-dataset scores

Other models publish higher F1 scores, but on their own test sets or narrow benchmarks. Here's every score we could find, side by side:

### Published scores from model READMEs

**Token-level models (same architecture class as ours):**

| Model | Published F1 | Benchmark used | Eval set relationship | This benchmark (9 datasets) |
|---|---|---|---|---|
| knowledgator/gliner-pii-large-v1.0 | **0.83** | synthetic-multi-pii-ner-v1 | Own test set | **0.268** |
| knowledgator/gliner-pii-base-v1.0 | **0.81** | synthetic-multi-pii-ner-v1 | Own test set | not benchmarked |
| knowledgator/gliner-pii-small-v1.0 | **0.77** | synthetic-multi-pii-ner-v1 | Own test set | **0.248** |
| knowledgator/gliner-pii-edge-v1.0 | **0.76** | synthetic-multi-pii-ner-v1 | Own test set | not benchmarked |
| knowledgator/gliner-multitask-v1.0 | **0.63** | CrossNER/MIT (7 datasets avg) | External | **0.256** |
| knowledgator/gliner-multitask-large-v0.5 | **0.62** | CrossNER/MIT (7 datasets avg) | External | **0.243** |
| urchade/gliner_token_medium-v1 | no scores | — | — | **0.188** |
| urchade/gliner_instruct-beta | no scores | — | — | **0.101** |

**markerV0 models (max_width=12, cannot detect long spans — different task):**

| Model | Published F1 | Benchmark used | Eval set relationship |
|---|---|---|---|
| nvidia/gliner-PII | **0.87** | nvidia/Nemotron-PII | Own training data |
| nvidia/gliner-PII | **0.70** | Argilla PII | External |
| nvidia/gliner-PII | **0.64** | AI4Privacy | External |
| gretelai/gretel-gliner-bi-large-v1.0 | **0.95** | gretel-pii-masking-en-v1 | Own test set |

### What this tells us

1. **Everyone scores high on their own data.** Knowledgator: 0.83 on own set, 0.268 on ours. NVIDIA: 0.87 on own set, 0.64-0.70 on external. This is normal and expected.

2. **External benchmark scores are much lower.** Knowledgator's multitask models score 0.62-0.63 on CrossNER/MIT (general NER, not PII). NVIDIA scores 0.64 on AI4Privacy (external PII).

3. **Our 0.341 is on a harder benchmark.** 9 diverse datasets including Portuguese PII, pubmed medical NER, multilingual synthetics, and other models' training data. Mean F1 across all of these will naturally be lower than a single-dataset score.

4. **These results need independent verification.** We may have evaluation bugs, label alignment issues, or dataset overlap we haven't caught. The full harness and data are available for review.

### TODO: direct comparison on same benchmarks

To properly compare against published numbers, we should evaluate our models on:

- [ ] synthetic-multi-pii-ner-v1 (Knowledgator's benchmark, where they score 0.83)
- [ ] CrossNER/MIT (7 datasets, where knowledgator multitask scores 0.63)
- [ ] Argilla PII (where NVIDIA scores 0.70)
- [ ] AI4Privacy (where NVIDIA scores 0.64)
- [ ] gretel-pii-masking-en-v1 (where Gretel scores 0.95)

This would allow apples-to-apples comparison on their chosen benchmarks.

## Architecture note: token_level vs markerV0

| Property | token_level | markerV0 |
|---|---|---|
| Entity span limit | Configurable (`max_width`, typically 100) | Hard cap at 12 tokens |
| Long PII detection | Yes (medical data, political opinions, etc.) | No — truncates at 12 tokens |
| Models using it | ~12 public models | ~80+ public models |
| NVIDIA gliner-PII | No | Yes |
| Gretel gliner-bi-large | No | Yes |

Models using `markerV0` with `max_width=12` cannot detect entities longer than 12 tokens. This makes them unsuitable for sensitive PII categories like medical records, political opinions, or religious convictions, which are often full sentences or paragraphs. All arthrod models use `token_level` with `max_width=100`.
