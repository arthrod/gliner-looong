"""
Metrics for span extraction / PII extraction.

We compute multiple variants because long spans make boundary-perfect matching brittle:

- strict: label + exact (start,end)
- overlap: label + IoU >= threshold
- text_exact: label + exact normalized text
- text_fuzzy: label + fuzzy similarity >= threshold (useful for "nearly right" long spans)

We also report:
- per-label precision/recall/F1
- performance vs span length bucket
- substring-rate (predicted text is actually a substring at its span)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Any, Optional
from collections import defaultdict, Counter

from rapidfuzz import fuzz

from .plugins import NORMALIZERS


@dataclass(frozen=True)
class Span:
    label: str
    start: int
    end: int   # exclusive
    text: str
    confidence: Optional[float] = None

    @property
    def length(self) -> int:
        return max(0, self.end - self.start)


def iou(a: Span, b: Span) -> float:
    inter = max(0, min(a.end, b.end) - max(a.start, b.start))
    union = max(a.end, b.end) - min(a.start, b.start)
    if union <= 0:
        return 0.0
    return inter / union


def _bucket_len(n: int) -> str:
    # crude but practical buckets for "span length vs quality"
    if n <= 4:
        return "len<=4"
    if n <= 8:
        return "5-8"
    if n <= 16:
        return "9-16"
    if n <= 32:
        return "17-32"
    if n <= 64:
        return "33-64"
    if n <= 128:
        return "65-128"
    return "129+"


def _prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * p * r) / (p + r) if (p + r) > 0 else 0.0
    return {"precision": p, "recall": r, "f1": f1}


def match_strict(gold: List[Span], pred: List[Span]) -> Tuple[int, int, int, Dict[str, Dict[str, int]]]:
    """
    Match by exact (label,start,end). Returns tp,fp,fn and per-label counts.
    """
    gold_set = {(s.label, s.start, s.end) for s in gold}
    pred_set = {(s.label, s.start, s.end) for s in pred}

    tp_set = gold_set & pred_set
    fp_set = pred_set - gold_set
    fn_set = gold_set - pred_set

    per_label = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    for lab, _, _ in tp_set:
        per_label[lab]["tp"] += 1
    for lab, _, _ in fp_set:
        per_label[lab]["fp"] += 1
    for lab, _, _ in fn_set:
        per_label[lab]["fn"] += 1

    return len(tp_set), len(fp_set), len(fn_set), per_label


def match_overlap(
    gold: List[Span],
    pred: List[Span],
    iou_threshold: float = 0.5,
) -> Tuple[int, int, int, Dict[str, Dict[str, int]]]:
    """
    Greedy bipartite matching within each label by IoU threshold.
    """
    gold_by = defaultdict(list)
    pred_by = defaultdict(list)
    for s in gold:
        gold_by[s.label].append(s)
    for s in pred:
        pred_by[s.label].append(s)

    tp = fp = fn = 0
    per_label = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    for lab in set(gold_by) | set(pred_by):
        g = gold_by.get(lab, [])
        p = pred_by.get(lab, [])
        used_g = set()
        used_p = set()

        # precompute IoUs
        pairs = []
        for i, ps in enumerate(p):
            for j, gs in enumerate(g):
                pairs.append((iou(ps, gs), i, j))
        pairs.sort(reverse=True)  # best first

        for score, i, j in pairs:
            if score < iou_threshold:
                break
            if i in used_p or j in used_g:
                continue
            used_p.add(i)
            used_g.add(j)

        lab_tp = len(used_p)
        lab_fp = len(p) - lab_tp
        lab_fn = len(g) - lab_tp

        tp += lab_tp
        fp += lab_fp
        fn += lab_fn
        per_label[lab]["tp"] += lab_tp
        per_label[lab]["fp"] += lab_fp
        per_label[lab]["fn"] += lab_fn

    return tp, fp, fn, per_label


def match_text_exact(
    gold: List[Span],
    pred: List[Span],
    normalizer: str = "basic",
) -> Tuple[int, int, int, Dict[str, Dict[str, int]]]:
    """
    Exact match by normalized text within each label (ignores offsets).
    Useful when models output correct strings but slightly shifted spans.
    """
    norm = NORMALIZERS[normalizer]
    gold_by = defaultdict(list)
    pred_by = defaultdict(list)
    for s in gold:
        gold_by[s.label].append(norm(s.text))
    for s in pred:
        pred_by[s.label].append(norm(s.text))

    tp = fp = fn = 0
    per_label = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    for lab in set(gold_by) | set(pred_by):
        g = Counter(gold_by.get(lab, []))
        p = Counter(pred_by.get(lab, []))
        lab_tp = sum((g & p).values())
        lab_fp = sum((p - g).values())
        lab_fn = sum((g - p).values())
        tp += lab_tp
        fp += lab_fp
        fn += lab_fn
        per_label[lab]["tp"] += lab_tp
        per_label[lab]["fp"] += lab_fp
        per_label[lab]["fn"] += lab_fn

    return tp, fp, fn, per_label


def match_text_fuzzy(
    gold: List[Span],
    pred: List[Span],
    normalizer: str = "aggressive",
    similarity_threshold: int = 90,
) -> Tuple[int, int, int, Dict[str, Dict[str, int]]]:
    """
    Greedy match by token/char similarity (RapidFuzz ratio) within each label.
    This is intentionally forgiving for long spans with punctuation/spacing differences.
    """
    norm = NORMALIZERS[normalizer]
    gold_by = defaultdict(list)
    pred_by = defaultdict(list)
    for s in gold:
        gold_by[s.label].append((s, norm(s.text)))
    for s in pred:
        pred_by[s.label].append((s, norm(s.text)))

    tp = fp = fn = 0
    per_label = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    for lab in set(gold_by) | set(pred_by):
        g = gold_by.get(lab, [])
        p = pred_by.get(lab, [])

        used_g = set()
        used_p = set()

        pairs = []
        for i, (_, pn) in enumerate(p):
            for j, (_, gn) in enumerate(g):
                sim = fuzz.ratio(pn, gn)
                pairs.append((sim, i, j))
        pairs.sort(reverse=True)

        for sim, i, j in pairs:
            if sim < similarity_threshold:
                break
            if i in used_p or j in used_g:
                continue
            used_p.add(i)
            used_g.add(j)

        lab_tp = len(used_p)
        lab_fp = len(p) - lab_tp
        lab_fn = len(g) - lab_tp

        tp += lab_tp
        fp += lab_fp
        fn += lab_fn
        per_label[lab]["tp"] += lab_tp
        per_label[lab]["fp"] += lab_fp
        per_label[lab]["fn"] += lab_fn

    return tp, fp, fn, per_label


def summarize_counts(per_label: Dict[str, Dict[str, int]]) -> Dict[str, Dict[str, float]]:
    out = {}
    for lab, c in per_label.items():
        out[lab] = _prf(c["tp"], c["fp"], c["fn"])
        out[lab].update(c)
    return out


def compute_all_metrics(
    gold: List[Span],
    pred: List[Span],
    iou_threshold: float = 0.5,
    fuzzy_threshold: int = 90,
    normalizer_exact: str = "basic",
    normalizer_fuzzy: str = "aggressive",
) -> Dict[str, Any]:
    strict_tp, strict_fp, strict_fn, strict_pl = match_strict(gold, pred)
    overlap_tp, overlap_fp, overlap_fn, overlap_pl = match_overlap(gold, pred, iou_threshold=iou_threshold)
    tex_tp, tex_fp, tex_fn, tex_pl = match_text_exact(gold, pred, normalizer=normalizer_exact)
    tf_tp, tf_fp, tf_fn, tf_pl = match_text_fuzzy(gold, pred, normalizer=normalizer_fuzzy, similarity_threshold=fuzzy_threshold)

    return {
        "strict": {"counts": {"tp": strict_tp, "fp": strict_fp, "fn": strict_fn}, **_prf(strict_tp, strict_fp, strict_fn),
                   "per_label": summarize_counts(strict_pl)},
        "overlap": {"counts": {"tp": overlap_tp, "fp": overlap_fp, "fn": overlap_fn}, **_prf(overlap_tp, overlap_fp, overlap_fn),
                    "per_label": summarize_counts(overlap_pl), "iou_threshold": iou_threshold},
        "text_exact": {"counts": {"tp": tex_tp, "fp": tex_fp, "fn": tex_fn}, **_prf(tex_tp, tex_fp, tex_fn),
                       "per_label": summarize_counts(tex_pl), "normalizer": normalizer_exact},
        "text_fuzzy": {"counts": {"tp": tf_tp, "fp": tf_fp, "fn": tf_fn}, **_prf(tf_tp, tf_fp, tf_fn),
                       "per_label": summarize_counts(tf_pl), "normalizer": normalizer_fuzzy,
                       "similarity_threshold": fuzzy_threshold},
    }


def metrics_by_length(
    gold: List[Span],
    pred: List[Span],
    iou_threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Bucket gold spans by length (chars) and compute overlap PRF within each bucket.
    """
    # bucket -> list[Span]
    buckets = defaultdict(list)
    for s in gold:
        buckets[_bucket_len(s.length)].append(s)

    out = {}
    for b, gspans in buckets.items():
        tp, fp, fn, _pl = match_overlap(gspans, [p for p in pred if p.label in {s.label for s in gspans}],
                                        iou_threshold=iou_threshold)
        out[b] = {**_prf(tp, fp, fn), "tp": tp, "fp": fp, "fn": fn, "n_gold": len(gspans)}
    return out
