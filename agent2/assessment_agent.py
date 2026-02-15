# assessment_agent.py — pure argmax triage (Green, Yellow, Orange, Red, Black)
from __future__ import annotations

from typing import Dict, Any, List, Tuple
import os

from assessment_features import extract_vital_flags, keyword_severity
from clinicalbert_infer import ClinicalBERTScorer  # loads ckpt via CLINICALBERT_CKPT

# ---------------- Labels / severity order ----------------
LABELS = ["Green", "Yellow", "Orange", "Red", "Black"]
LEVEL = {"Green": 0, "Yellow": 1, "Orange": 2, "Red": 3, "Black": 4}
INV_LEVEL = {v: k for k, v in LEVEL.items()}

# ---------------- Load ClinicalBERT at import (fail fast if misconfigured) ----------------
_CLINIC_BERT = ClinicalBERTScorer()

# ---------------- Helpers ----------------
def _clinicalbert_score(text_blob: str) -> Tuple[float, Dict[str, Any]]:
    """
    Returns:
      contrib: numeric contribution for the legacy rules score,
      meta: {probs: [G,Y,O,R,B], pred: str}
    NOTE: This does not modify probabilities; it's only a scalar for legacy scoring.
    """
    out = _CLINIC_BERT.score_text(text_blob or "")
    probs = out["probs"]  # [G, Y, O, R, B]
    # Weighted contribution: 1*Orange + 2*Red + 3*Black (legacy score flavor)
    contrib = float(probs[2]) * 1.0 + float(probs[3]) * 2.0 + float(probs[4]) * 3.0
    return contrib, {"probs": probs, "pred": out["pred"]}

def _score_from_flags(flags_scores: Dict[str, float], weights: Dict[str, float]) -> float:
    score = 0.0
    for k, v in (flags_scores or {}).items():
        base = float(weights.get(k.split("_")[0], 1.0))  # e.g., spo2, sbp, hr, rr, temp, gcs
        score += base * float(v)
    return score

def _accident_score(accident: Dict[str, Any]) -> Tuple[float, List[str]]:
    """Simple bleeding heuristic from image pipeline, if present."""
    if not accident:
        return 0.0, []
    bleed_ratio = float(accident.get("red_area_ratio", 0.0))
    if bleed_ratio >= 0.10:
        return 4.0, [f"Massive bleeding estimate (ratio={bleed_ratio:.2%})"]  # closer to Black
    if bleed_ratio >= 0.08:
        return 3.0, [f"Severe bleeding estimate (ratio={bleed_ratio:.2%})"]
    if bleed_ratio >= 0.03:
        return 2.0, [f"Moderate bleeding estimate (ratio={bleed_ratio:.2%})"]
    if bleed_ratio >= 0.01:
        return 1.0, [f"Minor bleeding estimate (ratio={bleed_ratio:.2%})"]
    return 0.0, []

def _age_flag(age: Any) -> Tuple[float, List[str]]:
    try:
        a = int(age)
    except Exception:
        return 0.0, []
    if a >= 65:
        return 1.0, ["Elderly patient (>=65y)"]
    return 0.0, []

def _pick_tag_from_score(total: float) -> str:
    """
    Rule-score thresholds only (for legacy context/explanation).
    This does NOT affect the final tag (which is pure argmax).
    """
    if total >= 28:
        return "Black"
    if total >= 18:
        return "Red"
    if total >= 10:
        return "Orange"
    if total >= 5:
        return "Yellow"
    return "Green"

def _care_suggestions(factors: List[str], values: Dict[str, Any], cfg: Dict[str, Any]) -> List[str]:
    tips: List[str] = []
    spo2 = values.get("spo2"); sbp = values.get("sbp"); rr = values.get("rr"); temp = values.get("temp"); gcs = values.get("gcs")

    # vitals-driven tips
    if spo2 is not None and spo2 < cfg["thresholds"]["spo2"]["yellow"]:
        tips.append(cfg["care_suggestions"]["low_spo2"])
    if sbp is not None and sbp < cfg["thresholds"]["sbp"]["yellow"]:
        tips.append(cfg["care_suggestions"]["hypotension"])
    if rr is not None and rr >= cfg["thresholds"]["rr"]["orange"]:
        tips.append(cfg["care_suggestions"]["resp_distress"])
    if temp is not None and temp >= cfg["thresholds"]["temp"]["yellow_high"]:
        tips.append(cfg["care_suggestions"]["hyperthermia"])
    if temp is not None and temp <= cfg["thresholds"]["temp"]["orange_low"]:
        tips.append(cfg["care_suggestions"]["hypothermia"])

    lf = [str(f or "") for f in (factors or [])]
    if any("bleeding" in f.lower() for f in lf):
        if any(("massive" in f.lower()) or ("severe" in f.lower()) for f in lf):
            tips.append(cfg["care_suggestions"]["severe_bleeding"])
        else:
            tips.append(cfg["care_suggestions"]["moderate_bleeding"])
    if any("gcs" in f.lower() for f in lf):
        tips.append(cfg["care_suggestions"]["neuro_impair"])

    # de-duplicate
    seen, uniq = set(), []
    for t in tips:
        if t not in seen:
            uniq.append(t); seen.add(t)
    return uniq

# ---------------- Main API (pure argmax final decision) ----------------
def assess(payload: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    payload:
      {
        "vitals": {spo2,sbp,rr,temp,gcs,hr?},
        "symptoms_text": str,
        "history_text": str,
        "age": int|None,
        "accident": {"red_area_ratio": float, ...} | {}
      }
    cfg: thresholds/weights/keywords/care_suggestions
    """
    # ---- Inputs ----
    vitals = payload.get("vitals") or {}
    vit = extract_vital_flags(vitals, cfg["thresholds"])

    text_blob = " ".join([
        payload.get("symptoms_text") or "",
        payload.get("history_text") or "",
    ]).strip()
    if not text_blob:
        raise ValueError("symptoms_text or history_text is required (ClinicalBERT is mandatory).")

    hits = keyword_severity(text_blob, cfg["keyword_buckets"])

    # ---- Accumulators ----
    score = 0.0
    contrib: List[str] = []

    # ---- ClinicalBERT (probabilities; no manipulation) ----
    clin_contrib, clin_meta = _clinicalbert_score(text_blob)
    probs = (clin_meta.get("probs") or [0, 0, 0, 0, 0])  # [G,Y,O,R,B]
    contrib.append(
        f"ClinicalBERT: {clin_meta['pred']} "
        f"(black={probs[4]:.2f}, red={probs[3]:.2f}, orange={probs[2]:.2f})"
    )

    # ---- Vitals → legacy score (for rule_tag context/explanation) ----
    score += _score_from_flags(vit.get("scores", {}), cfg["weights"])
    contrib += [f for _, f in vit.get("flags", [])]

    # ---- Keyword heuristic → legacy score (for rule_tag context/explanation) ----
    sym_score = 0.0
    if hits.get("red"):
        sym_score += 3.0; contrib.append(f"Severe symptom keywords: {', '.join(hits['red'][:5])}")
    if hits.get("orange"):
        sym_score += 2.0; contrib.append(f"Moderate symptom keywords: {', '.join(hits['orange'][:5])}")
    if hits.get("yellow"):
        sym_score += 1.0; contrib.append(f"Mild symptom keywords: {', '.join(hits['yellow'][:5])}")
    score += float(cfg["weights"].get("symptom_keywords", 3.0)) * sym_score

    # ---- Accident heuristic ----
    acc_score, acc_flags = _accident_score(payload.get("accident") or {})
    if acc_score > 0:
        score += float(cfg["weights"].get("accident_bleeding", 3.0)) * acc_score
        contrib += acc_flags

    # ---- Age heuristic ----
    age_score, age_flags = _age_flag(payload.get("age"))
    if age_score > 0:
        score += float(cfg["weights"].get("age_elderly", 1.0)) * age_score
        contrib += age_flags

    # ---- Rule tag from numeric legacy score (for display only) ----
    # Include model contribution so the rule score in the UI remains meaningful.
    score += float(cfg["weights"].get("symptom_keywords", 3.0)) * float(clin_contrib)
    rule_tag = _pick_tag_from_score(score)

    # ---- Model tag = argmax (pure nearest probability) ----
    model_idx = max(range(5), key=lambda i: probs[i])
    model_tag = LABELS[model_idx]
    contrib.append(f"Model tag (argmax): {model_tag}")

    # ---- FINAL DECISION: PURE ARGMAX ----
    tag = model_tag
    contrib.append("Decision: argmax (highest probability)")

    # ---- Care suggestions (draft) ----
    tips = _care_suggestions(contrib, vit.get("values", {}), cfg)
    # (Optional informational nudge; doesn't affect the final tag)
    if probs[4] >= 0.10 or probs[3] >= 0.30:
        tips.append("Activate emergency protocol; rapid assessment and resource allocation.")
    # de-dup (preserve order)
    tips = list(dict.fromkeys(tips))

    explanation = {
        "score": round(float(score), 2),
        "factors": contrib[:10],
        "keyword_hits": hits,
        "clinicalbert": {"probs": probs, "pred": clin_meta["pred"]},
        "rule_tag": rule_tag,
        "model_tag": model_tag,
    }
    return {"triage_tag": tag, "explanation": explanation, "care_suggestions_draft": tips}

__all__ = ["assess"]
