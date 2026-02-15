# assessment_features.py — tiny helpers used by assessment_agent.py
from __future__ import annotations
from typing import Any, Dict, List, Tuple

def _to_float(x):
    try:
        if x is None: return None
        s = str(x).strip()
        if s == "": return None
        return float(s)
    except Exception:
        return None

def extract_vital_flags(vitals: Dict[str, Any], thresholds: Dict[str, Any]) -> Dict[str, Any]:
    """
    Turns vitals into:
      - values: normalized floats we can display
      - scores: simple flag scores keyed by vital prefix (spo2/sbp/rr/temp/gcs) so
                assessment_agent._score_from_flags can weight them
      - flags:  list of (score, human-readable) entries for the explanation panel
    thresholds example in cfg:
      thresholds = {
        "spo2": {"yellow": 94, "orange": 90},
        "sbp":  {"yellow": 100, "orange": 90},
        "rr":   {"orange": 24},
        "temp": {"yellow_high": 38.0, "orange_low": 35.0},
        "gcs":  {"orange": 13},
      }
    """
    thr = thresholds or {}

    spo2 = _to_float(vitals.get("spo2"))
    sbp  = _to_float(vitals.get("sbp"))
    rr   = _to_float(vitals.get("rr"))
    temp = _to_float(vitals.get("temp"))
    gcs  = _to_float(vitals.get("gcs"))
    hr   = _to_float(vitals.get("hr"))  # optional, not scored by default

    values = {"spo2": spo2, "sbp": sbp, "rr": rr, "temp": temp, "gcs": gcs, "hr": hr}

    scores: Dict[str, float] = {}
    flags: List[Tuple[float, str]] = []

    # SpO2
    if spo2 is not None:
        y = (thr.get("spo2") or {}).get("yellow")
        o = (thr.get("spo2") or {}).get("orange")
        if o is not None and spo2 < o:
            scores["spo2_low"] = 2.0
            flags.append((2.0, f"Low SpO₂ {spo2:.0f}% (<{o}%)"))
        elif y is not None and spo2 < y:
            scores["spo2_low"] = 1.0
            flags.append((1.0, f"Low SpO₂ {spo2:.0f}% (<{y}%)"))

    # SBP
    if sbp is not None:
        y = (thr.get("sbp") or {}).get("yellow")
        o = (thr.get("sbp") or {}).get("orange")
        if o is not None and sbp < o:
            scores["sbp_low"] = 2.0
            flags.append((2.0, f"Low SBP {sbp:.0f} mmHg (<{o})"))
        elif y is not None and sbp < y:
            scores["sbp_low"] = 1.0
            flags.append((1.0, f"Low SBP {sbp:.0f} mmHg (<{y})"))

    # RR
    if rr is not None:
        o = (thr.get("rr") or {}).get("orange")
        if o is not None and rr >= o:
            scores["rr_high"] = 2.0
            flags.append((2.0, f"Tachypnea RR {rr:.0f}/min (≥{o})"))

    # Temp
    if temp is not None:
        yh = (thr.get("temp") or {}).get("yellow_high")
        ol = (thr.get("temp") or {}).get("orange_low")
        if yh is not None and temp >= yh:
            scores["temp_high"] = 1.0
            flags.append((1.0, f"Fever {temp:.1f}°C (≥{yh})"))
        if ol is not None and temp <= ol:
            scores["temp_low"] = 2.0
            flags.append((2.0, f"Hypothermia {temp:.1f}°C (≤{ol})"))

    # GCS
    if gcs is not None:
        o = (thr.get("gcs") or {}).get("orange")
        if o is not None and gcs < o:
            scores["gcs_low"] = 2.0
            flags.append((2.0, f"Low GCS {gcs:.0f} (<{o})"))

    return {"values": values, "scores": scores, "flags": flags}

def keyword_severity(text: str, keyword_buckets: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """
    Very lightweight keyword matcher used for explanation only.
    Returns dict with keys 'red', 'orange', 'yellow' each containing matched terms.
    """
    text_l = (text or "").lower()
    hits = {"red": [], "orange": [], "yellow": []}
    if not keyword_buckets:
        return hits

    for sev in ("red", "orange", "yellow"):
        kws = (keyword_buckets.get(sev) or [])
        found = []
        for k in kws:
            k = (k or "").strip().lower()
            if not k:
                continue
            if k in text_l:
                found.append(k)
        # keep unique order
        seen = set()
        hits[sev] = [k for k in found if not (k in seen or seen.add(k))]
    return hits