#!/usr/bin/env python3
"""
Zero-shot baseline evaluation for 3 models on the normalized PII dataset.

Models:
  - nvidia/gliner-PII              (GLiNER v1, PII-specialized)
  - urchade/gliner_multi_pii-v1    (GLiNER v1, multilingual PII)
  - fastino/gliner2-multi-v1       (GLiNER2, multilingual)

Experiments:
  A) Default descriptions — all 3 models at default threshold
  B) Improved descriptions — GLiNER2 only (v1 models ignore descriptions)
  C) Threshold sweep — all GLiNER v1 models (0.1–0.7)

All experiments report pii_short vs pii_long breakdowns.

Usage:
    python scripts/baseline.py --config configs/instance1_gliner1_short.yaml
    python scripts/baseline.py --config configs/instance1_gliner1_short.yaml --set eval.max_examples=500
"""

import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from scripts.utils import (
    build_argparser,
    load_config_with_overrides,
    deterministic_split,
    iter_jsonl,
    write_jsonl,
)
from scripts.plugins import (
    get_labels,
    normalize_label_key,
    DEFAULT_DESCRIPTIONS,
    LABEL_SETS,
)
from scripts.metrics import Span, compute_all_metrics

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
# (tag, hf_name, model_family)  —  model_family is "gliner1" or "gliner2"
MODELS: List[Tuple[str, str, str]] = [
    ("nvidia_pii",      "nvidia/gliner-PII",           "gliner1"),
    ("urchade_pii",     "urchade/gliner_multi_pii-v1", "gliner1"),
    ("gliner2_multi",   "fastino/gliner2-multi-v1",    "gliner2"),
]

NORMALIZED_FILE = "output_normalized.jsonl"

TEXT_FIELD = "generated_sample_pii"
ANN_FIELD = "items_used"
ID_FIELD = "_id"

# ---------------------------------------------------------------------------
# Improved descriptions
# ---------------------------------------------------------------------------
IMPROVED_DESCRIPTIONS: Dict[str, str] = {
    "surnames": (
        "Family name, last name, or surname of a person. "
        "In Brazilian Portuguese often appears after the first name, "
        "e.g. 'Silva', 'Santos', 'Oliveira'."
    ),
    "middle_name": (
        "Middle name of a person, appearing between the first name "
        "and the family name."
    ),
    "name": "Given name or first name of a person (not surname). Examples: 'Maria', 'João', 'Ana'.",
    "organization_affiliation": (
        "Name of an organization, union, political party, company, "
        "or institution that a person is affiliated with or a member of."
    ),
    "political_opinion": (
        "A person's political opinion, party preference, ideology, "
        "or political alignment expressed in text."
    ),
    "medical_data": (
        "Medical or health information: diagnoses, symptoms, treatments, "
        "prescriptions, conditions, or clinical history of a person."
    ),
    "sexual_data": (
        "Information about a person's sexual orientation, gender identity, "
        "or sexual behavior."
    ),
    "religious_conviction": (
        "A person's religious belief, faith, denomination, "
        "or spiritual conviction."
    ),
    "race_or_ethnicity": (
        "A person's race, ethnicity, skin color, or ethnic background."
    ),
    "creditcard": "Credit card number (typically 13-19 digits).",
    "cep": "Brazilian postal code (CEP), typically 8 digits formatted as XXXXX-XXX.",
    "cpf": "Brazilian individual taxpayer ID (CPF), 11 digits formatted as XXX.XXX.XXX-XX.",
    "rg": "Brazilian identity card number (RG / Registro Geral).",
    "pis": "Brazilian social integration number (PIS/PASEP), 11 digits.",
    "building_number": "House or building number in a street address (e.g. '123', '1450').",
    "state_abbr": "Two-letter Brazilian state abbreviation (e.g. 'SP', 'RJ', 'MG').",
    "neighborhood": "Neighborhood, bairro, or district name within a city.",
}

THRESHOLD_SWEEP = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]

PII_SHORT_LABELS = set(LABEL_SETS["pii_short"])
PII_LONG_LABELS = set(LABEL_SETS["pii_long"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def extract_entities(items_used: Any) -> Dict[str, List[str]]:
    ents: Dict[str, List[str]] = defaultdict(list)
    if not isinstance(items_used, list):
        return {}
    for item in items_used:
        if not isinstance(item, dict):
            continue
        for k, v in item.items():
            if v is None:
                continue
            if isinstance(v, (int, float)):
                v = str(v)
            if not isinstance(v, str):
                continue
            v = v.strip()
            if not v:
                continue
            ents[normalize_label_key(k)].append(v)
    out = {}
    for lab, vals in ents.items():
        seen = set()
        uniq = []
        for val in vals:
            if val not in seen:
                seen.add(val)
                uniq.append(val)
        out[lab] = uniq
    return out


def find_char_spans(text: str, entities: Dict[str, List[str]]) -> List[Span]:
    spans: List[Span] = []
    text_lower = text.lower()
    for lab, vals in entities.items():
        for val in vals:
            start = text_lower.find(val.lower())
            if start < 0:
                continue
            end = start + len(val)
            spans.append(Span(label=lab, start=start, end=end, text=text[start:end]))
    return spans


def predict_gliner1(model, text: str, labels: List[str], threshold: float) -> List[Span]:
    raw = model.predict_entities(text, labels, threshold=threshold)
    out: List[Span] = []
    if isinstance(raw, list):
        for it in raw:
            if not isinstance(it, dict):
                continue
            lab = it.get("label") or it.get("entity") or it.get("type")
            out.append(Span(
                label=lab,
                start=int(it.get("start", -1)),
                end=int(it.get("end", -1)),
                text=str(it.get("text", "")),
                confidence=it.get("score", it.get("confidence")),
            ))
    return [s for s in out if s.start >= 0 and s.end >= 0]


def predict_gliner2(model, text: str, labels_or_desc, labels_set: set) -> List[Span]:
    try:
        raw = model.extract_entities(text, labels_or_desc, include_confidence=True, include_spans=True)
    except TypeError:
        try:
            raw = model.extract_entities(text, labels_or_desc, include_spans=True)
        except TypeError:
            raw = model.extract_entities(text, labels_or_desc)

    out: List[Span] = []
    ents = raw.get("entities", raw) if isinstance(raw, dict) else raw
    if isinstance(ents, dict):
        for lab, items in ents.items():
            if lab not in labels_set:
                continue
            if not isinstance(items, list):
                continue
            for it in items:
                if isinstance(it, str):
                    start = text.find(it)
                    end = start + len(it) if start >= 0 else -1
                    out.append(Span(label=lab, start=start, end=end, text=it))
                elif isinstance(it, dict):
                    t = it.get("text", "")
                    start = it.get("start", -1)
                    end = it.get("end", -1)
                    conf = it.get("confidence", it.get("score"))
                    out.append(Span(label=lab, start=int(start), end=int(end), text=t, confidence=conf))
    return [s for s in out if s.start >= 0 and s.end >= 0]


def split_spans_by_tier(spans: List[Span]):
    short = [s for s in spans if s.label in PII_SHORT_LABELS]
    long = [s for s in spans if s.label in PII_LONG_LABELS]
    return short, long


def compute_tiered_metrics(gold: List[Span], pred: List[Span], iou_thr: float, fuzzy_thr: int) -> Dict[str, Any]:
    gold_s, gold_l = split_spans_by_tier(gold)
    pred_s, pred_l = split_spans_by_tier(pred)
    return {
        "all": compute_all_metrics(gold, pred, iou_threshold=iou_thr, fuzzy_threshold=fuzzy_thr),
        "pii_short": compute_all_metrics(gold_s, pred_s, iou_threshold=iou_thr, fuzzy_threshold=fuzzy_thr),
        "pii_long": compute_all_metrics(gold_l, pred_l, iou_threshold=iou_thr, fuzzy_threshold=fuzzy_thr),
    }


def build_description_dict(labels: List[str], overrides: Dict[str, str] | None = None) -> Dict[str, str]:
    d = {}
    for lab in labels:
        d[lab] = DEFAULT_DESCRIPTIONS.get(lab, f"Entity of type '{lab}'.")
    if overrides:
        d.update({k: v for k, v in overrides.items() if k in d})
    return d


def filter_by_threshold(preds_list: List[List[Span]], thr: float) -> List[Span]:
    out = []
    for preds in preds_list:
        out.extend(s for s in preds if s.confidence is None or s.confidence >= thr)
    return out


def flatten_preds(preds_list: List[List[Span]]) -> List[Span]:
    return [s for preds in preds_list for s in preds]


def fmt_f1_row(tag: str, metrics: Dict[str, Any], mode: str = "text_exact") -> str:
    a = metrics["all"][mode]
    s = metrics["pii_short"][mode]
    l = metrics["pii_long"][mode]
    return f"  {tag:45s}  all={a['f1']:.4f}  short={s['f1']:.4f}  long={l['f1']:.4f}"


def fmt_per_label(metrics: Dict[str, Any], mode: str = "text_exact") -> str:
    per = metrics["all"][mode].get("per_label", {})
    lines = []
    for lab in sorted(per):
        m = per[lab]
        tier = "S" if lab in PII_SHORT_LABELS else "L"
        lines.append(
            f"    [{tier}] {lab:30s}  P={m['precision']:.4f}  R={m['recall']:.4f}  "
            f"F1={m['f1']:.4f}  (tp={m['tp']} fp={m['fp']} fn={m['fn']})"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = build_argparser()
    ap.add_argument("--data", type=str, default=None, help="Path to normalized JSONL")
    args = ap.parse_args()
    cfg = load_config_with_overrides(args)

    eval_cfg = cfg.get("eval", {})
    data_cfg = cfg.get("data", {})
    runtime = cfg.get("runtime", {})
    train_cfg = cfg.get("train", {})

    out_root = Path(runtime.get("output_root", ".")).expanduser().resolve()
    run_dir = out_root / "runs" / "baseline"
    run_dir.mkdir(parents=True, exist_ok=True)

    data_path = Path(args.data or (out_root / NORMALIZED_FILE)).expanduser().resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Normalized data not found: {data_path}")

    ratios = (
        float(data_cfg.get("train_ratio", 0.98)),
        float(data_cfg.get("val_ratio", 0.01)),
        float(data_cfg.get("test_ratio", 0.01)),
    )
    seed = int(data_cfg.get("seed", 42))

    label_set = eval_cfg.get("label_set", train_cfg.get("label_set", "pii_all"))
    labels = get_labels(label_set)
    labels_set = set(labels)

    default_threshold = float(eval_cfg.get("threshold", 0.3))
    max_examples = eval_cfg.get("max_examples", 2000)
    if max_examples is not None:
        max_examples = int(max_examples)

    iou_thr = float(eval_cfg.get("iou_threshold", 0.5))
    fuzzy_thr = int(eval_cfg.get("fuzzy_threshold", 90))

    desc_default = build_description_dict(labels)
    desc_improved = build_description_dict(labels, overrides=IMPROVED_DESCRIPTIONS)

    # ------------------------------------------------------------------
    # Build test set
    # ------------------------------------------------------------------
    print(f"[baseline] Streaming {data_path} to collect test split ...")
    test_examples: List[Dict[str, Any]] = []
    n_total = 0
    for row in iter_jsonl(data_path):
        n_total += 1
        ex_id = row.get(ID_FIELD, str(n_total))
        if deterministic_split(str(ex_id), seed=seed, ratios=ratios) != "test":
            continue
        text = row.get(TEXT_FIELD)
        if not isinstance(text, str) or not text.strip():
            continue
        text = text.strip()
        entities = extract_entities(row.get(ANN_FIELD))
        entities = {lab: vals for lab, vals in entities.items() if lab in labels_set}
        gold_spans = find_char_spans(text, entities)
        test_examples.append({"id": str(ex_id), "text": text, "entities": entities, "gold_spans": gold_spans})
        if max_examples is not None and len(test_examples) >= max_examples:
            break

    print(f"[baseline] Scanned {n_total:,} rows -> {len(test_examples):,} test examples")
    if not test_examples:
        print("[baseline] No test examples. Check config.")
        return

    all_gold = [s for ex in test_examples for s in ex["gold_spans"]]

    # ------------------------------------------------------------------
    # Load all models
    # ------------------------------------------------------------------
    loaded_models: Dict[str, Any] = {}  # tag -> model object
    model_meta: Dict[str, Dict[str, str]] = {}  # tag -> {hf_name, family}

    from gliner import GLiNER

    for tag, hf_name, family in MODELS:
        print(f"\n[baseline] Loading {tag}: {hf_name} ({family}) ...")
        if family == "gliner1":
            loaded_models[tag] = GLiNER.from_pretrained(hf_name)
        elif family == "gliner2":
            from gliner2 import GLiNER2
            loaded_models[tag] = GLiNER2.from_pretrained(hf_name)
        else:
            raise ValueError(f"Unknown family: {family}")
        model_meta[tag] = {"hf_name": hf_name, "family": family}
        print(f"  [{tag}] Loaded.")

    # ------------------------------------------------------------------
    # Run predictions for every model
    # ------------------------------------------------------------------
    min_threshold = min(THRESHOLD_SWEEP)

    # preds_cache[tag] = List[List[Span]]  (per-example raw predictions)
    preds_cache: Dict[str, List[List[Span]]] = {}
    runtimes: Dict[str, float] = {}

    for tag, meta in model_meta.items():
        family = meta["family"]
        thr = min_threshold if family == "gliner1" else 0.0  # v1: predict at lowest sweep thr
        desc = desc_default if family == "gliner2" else None

        print(f"\n[baseline] Predicting: {tag} ({'thr=' + str(thr) if family == 'gliner1' else 'default desc'}) ...")
        model = loaded_models[tag]
        per_ex: List[List[Span]] = []
        t0 = time.time()
        for i, ex in enumerate(test_examples):
            if (i + 1) % 200 == 0:
                print(f"  [{tag}] {i+1}/{len(test_examples)} ({time.time()-t0:.1f}s)")
            try:
                if family == "gliner1":
                    preds = predict_gliner1(model, ex["text"], labels, thr)
                else:
                    preds = predict_gliner2(model, ex["text"], desc, labels_set)
            except Exception:
                preds = []
            per_ex.append(preds)
        elapsed = time.time() - t0
        preds_cache[tag] = per_ex
        runtimes[tag] = elapsed
        print(f"  [{tag}] Done in {elapsed:.1f}s ({len(test_examples)/max(elapsed,.001):.1f} ex/s)")

    # GLiNER2 improved descriptions (separate prediction pass)
    g2_tags = [tag for tag, m in model_meta.items() if m["family"] == "gliner2"]
    g2_improved_cache: Dict[str, List[List[Span]]] = {}
    g2_improved_runtimes: Dict[str, float] = {}

    for tag in g2_tags:
        print(f"\n[baseline] Predicting: {tag} (IMPROVED desc) ...")
        model = loaded_models[tag]
        per_ex: List[List[Span]] = []
        t0 = time.time()
        for i, ex in enumerate(test_examples):
            if (i + 1) % 200 == 0:
                print(f"  [{tag}-improved] {i+1}/{len(test_examples)} ({time.time()-t0:.1f}s)")
            try:
                preds = predict_gliner2(model, ex["text"], desc_improved, labels_set)
            except Exception:
                preds = []
            per_ex.append(preds)
        elapsed = time.time() - t0
        g2_improved_cache[tag] = per_ex
        g2_improved_runtimes[tag] = elapsed
        print(f"  [{tag}-improved] Done in {elapsed:.1f}s")

    # ==================================================================
    # EXPERIMENT A: Default descriptions — all models at default threshold
    # ==================================================================
    print(f"\n{'='*70}")
    print("  EXPERIMENT A: Default descriptions (all models)")
    print(f"{'='*70}")

    metrics_a: Dict[str, Dict[str, Any]] = {}
    for tag, meta in model_meta.items():
        if meta["family"] == "gliner1":
            pred_flat = filter_by_threshold(preds_cache[tag], default_threshold)
        else:
            pred_flat = flatten_preds(preds_cache[tag])
        m = compute_tiered_metrics(all_gold, pred_flat, iou_thr, fuzzy_thr)
        metrics_a[tag] = m

    print(f"\n  text_exact F1 (v1 threshold={default_threshold}):")
    for tag in model_meta:
        hf = model_meta[tag]["hf_name"]
        print(fmt_f1_row(f"{tag} ({hf})", metrics_a[tag]))

    for tag in model_meta:
        print(f"\n  {tag} per-label:")
        print(fmt_per_label(metrics_a[tag]))

    # ==================================================================
    # EXPERIMENT B: Improved descriptions (GLiNER2 models only)
    # ==================================================================
    print(f"\n{'='*70}")
    print("  EXPERIMENT B: Improved descriptions (GLiNER2)")
    print(f"{'='*70}")

    metrics_b: Dict[str, Dict[str, Any]] = {}
    for tag in g2_tags:
        pred_flat = flatten_preds(g2_improved_cache[tag])
        metrics_b[tag] = compute_tiered_metrics(all_gold, pred_flat, iou_thr, fuzzy_thr)

    print(f"\n  text_exact F1:")
    for tag in g2_tags:
        print(fmt_f1_row(f"{tag} default  desc", metrics_a[tag]))
        print(fmt_f1_row(f"{tag} improved desc", metrics_b[tag]))

    # Delta per label
    for tag in g2_tags:
        print(f"\n  Per-label delta for {tag} (improved - default), text_exact F1:")
        per_def = metrics_a[tag]["all"]["text_exact"].get("per_label", {})
        per_imp = metrics_b[tag]["all"]["text_exact"].get("per_label", {})
        all_labs = sorted(set(per_def) | set(per_imp))
        for lab in all_labs:
            f1_d = per_def.get(lab, {}).get("f1", 0.0)
            f1_i = per_imp.get(lab, {}).get("f1", 0.0)
            delta = f1_i - f1_d
            arrow = "+" if delta > 0 else ""
            marker = " ***" if abs(delta) > 0.05 else ""
            tier = "S" if lab in PII_SHORT_LABELS else "L"
            print(f"    [{tier}] {lab:30s}  default={f1_d:.4f}  improved={f1_i:.4f}  {arrow}{delta:.4f}{marker}")

        print(f"\n  {tag} improved per-label:")
        print(fmt_per_label(metrics_b[tag]))

    # ==================================================================
    # EXPERIMENT C: Threshold sweep (GLiNER v1 models)
    # ==================================================================
    print(f"\n{'='*70}")
    print("  EXPERIMENT C: Threshold sweep (GLiNER v1 models)")
    print(f"{'='*70}")

    v1_tags = [tag for tag, m in model_meta.items() if m["family"] == "gliner1"]
    sweep_results: Dict[str, Dict[float, Dict[str, Any]]] = {}

    for tag in v1_tags:
        print(f"\n  --- {tag} ({model_meta[tag]['hf_name']}) ---")
        sweep_results[tag] = {}
        for thr in THRESHOLD_SWEEP:
            preds_at_thr = filter_by_threshold(preds_cache[tag], thr)
            m = compute_tiered_metrics(all_gold, preds_at_thr, iou_thr, fuzzy_thr)
            sweep_results[tag][thr] = m
            n_preds = len(preds_at_thr)
            print(fmt_f1_row(f"thr={thr:.1f} (preds={n_preds:,})", m))

        for tier in ("all", "pii_short", "pii_long"):
            best_thr = max(THRESHOLD_SWEEP, key=lambda t: sweep_results[tag][t][tier]["text_exact"]["f1"])
            best_f1 = sweep_results[tag][best_thr][tier]["text_exact"]["f1"]
            print(f"  Best for {tier}: thr={best_thr} (F1={best_f1:.4f})")

    # ==================================================================
    # Save everything
    # ==================================================================
    output: Dict[str, Any] = {
        "metadata": {
            "models": {tag: model_meta[tag] for tag in model_meta},
            "label_set": label_set,
            "n_labels": len(labels),
            "n_test_examples": len(test_examples),
            "n_gold_spans": len(all_gold),
            "default_threshold": default_threshold,
        },
        "experiment_a": {
            "description": "Default descriptions, all models",
        },
        "experiment_b": {
            "description": "Improved descriptions (GLiNER2 only)",
            "descriptions_changed": {k: {"old": desc_default.get(k, ""), "new": v}
                                      for k, v in IMPROVED_DESCRIPTIONS.items() if k in labels_set},
        },
        "experiment_c": {
            "description": "Threshold sweep for GLiNER v1 models",
        },
    }

    # Experiment A per-model
    for tag in model_meta:
        output["experiment_a"][tag] = {
            "runtime_seconds": runtimes[tag],
            "metrics": metrics_a[tag],
        }

    # Experiment B per-model
    for tag in g2_tags:
        output["experiment_b"][f"{tag}_default"] = {"metrics": metrics_a[tag]}
        output["experiment_b"][f"{tag}_improved"] = {
            "runtime_seconds": g2_improved_runtimes[tag],
            "metrics": metrics_b[tag],
        }

    # Experiment C per-model
    for tag in v1_tags:
        output["experiment_c"][tag] = {
            str(thr): {
                tier: {
                    "text_exact_f1": sweep_results[tag][thr][tier]["text_exact"]["f1"],
                    "text_exact_precision": sweep_results[tag][thr][tier]["text_exact"]["precision"],
                    "text_exact_recall": sweep_results[tag][thr][tier]["text_exact"]["recall"],
                }
                for tier in ("all", "pii_short", "pii_long")
            }
            for thr in THRESHOLD_SWEEP
        }

    out_path = run_dir / "baseline_experiments.json"
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2))

    # Save per-model predictions
    for tag in model_meta:
        rows = []
        for ex, preds in zip(test_examples, preds_cache[tag]):
            rows.append({
                "id": ex["id"],
                "text": ex["text"][:300],
                "n_gold": len(ex["gold_spans"]),
                "n_pred": len(preds),
                "gold": [s.__dict__ for s in ex["gold_spans"]],
                "pred": [s.__dict__ for s in preds],
            })
        write_jsonl(run_dir / f"baseline_{tag}_predictions.jsonl", rows)

    for tag in g2_tags:
        rows = []
        for ex, preds in zip(test_examples, g2_improved_cache[tag]):
            rows.append({
                "id": ex["id"],
                "text": ex["text"][:300],
                "n_gold": len(ex["gold_spans"]),
                "n_pred": len(preds),
                "gold": [s.__dict__ for s in ex["gold_spans"]],
                "pred": [s.__dict__ for s in preds],
            })
        write_jsonl(run_dir / f"baseline_{tag}_improved_predictions.jsonl", rows)

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("  FINAL SUMMARY (text_exact F1)")
    print(f"{'='*70}")
    print(f"  {'':45s}  {'all':>8}  {'short':>8}  {'long':>8}")
    print(f"  {'─'*65}")

    for tag in model_meta:
        hf = model_meta[tag]["hf_name"]
        family = model_meta[tag]["family"]
        thr_note = f" thr={default_threshold}" if family == "gliner1" else ""
        print(fmt_f1_row(f"A. {tag} default{thr_note}", metrics_a[tag]))

    for tag in g2_tags:
        print(fmt_f1_row(f"B. {tag} improved desc", metrics_b[tag]))

    for tag in v1_tags:
        best_thr = max(THRESHOLD_SWEEP, key=lambda t: sweep_results[tag][t]["all"]["text_exact"]["f1"])
        print(fmt_f1_row(f"C. {tag} best thr={best_thr}", sweep_results[tag][best_thr]))

    print(f"\n[baseline] All artifacts written to: {run_dir}")
    print(f"[baseline] Main output: {out_path}")


if __name__ == "__main__":
    main()
