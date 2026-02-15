
import json
from typing import Dict, Any, List
from assessment_features import extract_vital_flags, keyword_severity

# --- ClinicalBERT integration (optional) ---
try:
    from clinicalbert_infer import ClinicalBERTScorer
    _CLINIC_BERT = ClinicalBERTScorer()
except Exception as _e:
    _CLINIC_BERT = None

def _clinicalbert_score(text_blob: str):
    if _CLINIC_BERT is None:
        return 0.0, {}
    out = _CLINIC_BERT.score_text(text_blob or "")
    # Convert probability of severity to a scalar contribution
    # e.g., weighted sum with emphasis on Red/Orange
    probs = out.get("probs",[0,0,0,0])
    contrib = probs[2]*1.0 + probs[3]*2.0  # Orange + 2*Red
    return contrib, {"probs": probs, "pred": out.get("pred")}


def _score_from_flags(flags_scores: Dict[str, float], weights: Dict[str, float]) -> float:
    score = 0.0
    for k, v in flags_scores.items():
        base = weights.get(k.split("_")[0], 1.0)  # base weight: spo2, sbp, hr, rr, temp, gcs
        score += base * float(v)
    return score

def _accident_score(accident: Dict[str, Any]):
    if not accident:
        return 0.0, []
    bleed_ratio = float(accident.get("red_area_ratio", 0.0))
    if bleed_ratio >= 0.08:
        return 3.0, [f"Severe bleeding estimate (ratio={bleed_ratio:.2%})"]
    if bleed_ratio >= 0.03:
        return 2.0, [f"Moderate bleeding estimate (ratio={bleed_ratio:.2%})"]
    if bleed_ratio >= 0.01:
        return 1.0, [f"Minor bleeding estimate (ratio={bleed_ratio:.2%})"]
    return 0.0, []

def _age_flag(age: Any):
    try:
        a = int(age)
    except Exception:
        return 0.0, []
    if a >= 65:
        return 1.0, ["Elderly patient (>=65y)"]
    return 0.0, []

def _pick_tag(total: float, vitals_factors: List[str], symptom_hits: Dict[str, List[str]]) -> str:
    # Guardrail: red symptom + red vital -> Red
    if symptom_hits.get("red") and any("red" in f for f in vitals_factors):
        return "Red"
    # Score thresholds (tunable)
    if total >= 22:
        return "Red"
    if total >= 12:
        return "Orange"
    if total >= 6:
        return "Yellow"
    return "Green"

def _care_suggestions(factors: List[str], values: Dict[str, Any], cfg: Dict[str, Any]) -> List[str]:
    tips = []
    spo2 = values.get("spo2"); sbp = values.get("sbp"); rr = values.get("rr"); temp = values.get("temp"); gcs = values.get("gcs")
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
    if any("bleeding" in f.lower() for f in factors):
        if any("Severe" in f for f in factors):
            tips.append(cfg["care_suggestions"]["severe_bleeding"])
        else:
            tips.append(cfg["care_suggestions"]["moderate_bleeding"])
    if any("GCS" in f for f in factors):
        tips.append(cfg["care_suggestions"]["neuro_impair"])
    # unique
    seen = set(); uniq = []
    for t in tips:
        if t not in seen:
            uniq.append(t); seen.add(t)
    return uniq

def assess(payload: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    vitals = payload.get("vitals") or {}
    vit = extract_vital_flags(vitals, cfg["thresholds"])

    text_blob = " ".join([payload.get("symptoms_text") or "", payload.get("history_text") or ""])
    hits = keyword_severity(text_blob, cfg["keyword_buckets"])  # rules

    # ClinicalBERT contribution (if model present)
    clin_contrib, clin_meta = _clinicalbert_score(text_blob)
    if clin_contrib > 0:
        score += cfg["weights"].get("symptom_keywords", 3.0) * clin_contrib


    score = 0.0
    contrib = []

    vit_score = _score_from_flags(vit["scores"], cfg["weights"])
    score += vit_score
    contrib += [f for _, f in vit["flags"]]

    sym_score = 0.0
    if hits["red"]:
        sym_score += 3.0
        contrib.append(f"Severe symptom keywords: {', '.join(hits['red'][:5])}")
    if hits["orange"]:
        sym_score += 2.0
        contrib.append(f"Moderate symptom keywords: {', '.join(hits['orange'][:5])}")
    if hits["yellow"]:
        sym_score += 1.0
        contrib.append(f"Mild symptom keywords: {', '.join(hits['yellow'][:5])}")
    score += cfg["weights"]["symptom_keywords"] * sym_score

    acc_score, acc_flags = _accident_score(payload.get("accident") or {})
    if acc_score > 0:
        score += cfg["weights"]["accident_bleeding"] * acc_score
        contrib += acc_flags

    age_score, age_flags = _age_flag(payload.get("age"))
    if age_score > 0:
        score += cfg["weights"]["age_elderly"] * age_score
        contrib += age_flags

    tag = _pick_tag(score, [x for x in contrib if isinstance(x, str)], hits)
    tips = _care_suggestions(contrib, vit["values"], cfg)

    explanation = {
        "score": round(score, 2),
        "factors": contrib[:10],
        "keyword_hits": hits, "clinicalbert": clin_meta
    }
    return {"triage_tag": tag, "explanation": explanation, "care_suggestions_draft": tips}
