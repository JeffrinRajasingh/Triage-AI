#!/usr/bin/env python3
import os, types, pathlib, json, base64, traceback
from typing import Optional, Dict, Any, List

from fastapi import FastAPI, UploadFile, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# ---------------- Optional fallback for missing `assessment_features`
def _ensure_assessment_features():
    try:
        import assessment_features  # noqa
        return
    except Exception:
        pass

    mf = types.ModuleType("assessment_features")

    def extract_vital_flags(vitals: Dict[str, Any], thresholds: Dict[str, Dict[str, float]]):
        # Kept for legacy path; will be bypassed if model_only=1
        vals: Dict[str, Optional[float]] = {}
        def _num(x):
            try: return float(x)
            except Exception: return None

        vals["spo2"] = _num(vitals.get("spo2"))
        vals["sbp"]  = _num(vitals.get("sbp"))
        vals["rr"]   = _num(vitals.get("rr"))
        vals["temp"] = _num(vitals.get("temp"))
        vals["gcs"]  = _num(vitals.get("gcs"))
        vals["hr"]   = _num(vitals.get("hr"))

        flags: List[tuple[str,str]] = []
        scores: Dict[str, float] = {}
        spo2, sbp, rr, temp, gcs = vals["spo2"], vals["sbp"], vals["rr"], vals["temp"], vals["gcs"]

        if spo2 is not None:
            if spo2 < thresholds["spo2"]["red"]:
                flags.append(("red", f"Very low SpO₂ ({spo2})")); scores["spo2_red"] = 2.0
            elif spo2 < thresholds["spo2"]["yellow"]:
                flags.append(("yellow", f"Low SpO₂ ({spo2})"));   scores["spo2_yellow"] = 1.0

        if sbp is not None:
            if sbp < thresholds["sbp"]["red"]:
                flags.append(("red", f"Very low SBP ({sbp})")); scores["sbp_red"] = 2.0
            elif sbp < thresholds["sbp"]["yellow"]:
                flags.append(("yellow", f"Low SBP ({sbp})"));   scores["sbp_yellow"] = 1.0

        if rr is not None:
            if rr >= thresholds["rr"]["orange"]:
                flags.append(("orange", f"Tachypnea RR={rr}")); scores["rr_orange"] = 1.5
            elif rr >= thresholds["rr"]["yellow"]:
                flags.append(("yellow", f"Elevated RR={rr}"));  scores["rr_yellow"] = 1.0

        if temp is not None:
            if temp >= thresholds["temp"]["orange_high"]:
                flags.append(("orange", f"Hyperthermia {temp}°C")); scores["temp_orange_high"] = 1.5
            elif temp >= thresholds["temp"]["yellow_high"]:
                flags.append(("yellow", f"Fever {temp}°C"));        scores["temp_yellow_high"] = 1.0
            if temp <= thresholds["temp"]["orange_low"]:
                flags.append(("orange", f"Hypothermia {temp}°C"));  scores["temp_orange_low"] = 1.5

        if gcs is not None:
            if gcs < 9:
                flags.append(("red", f"GCS<9 ({gcs})"));     scores["gcs_red"] = 2.0
            elif gcs < 13:
                flags.append(("orange", f"GCS<13 ({gcs})")); scores["gcs_orange"] = 1.5

        return flags, scores

    def keyword_severity(text: str, buckets: Dict[str, List[str]]):
        text_lower = (text or "").lower()
        hits = {"red": [], "orange": [], "yellow": []}
        for lvl, words in buckets.items():
            tl = text_lower
            for w in words:
                if isinstance(w, str) and w in tl:
                    hits[lvl].append(w)
        return hits

    mf.extract_vital_flags = extract_vital_flags
    mf.keyword_severity = keyword_severity
    import sys as _sys
    _sys.modules["assessment_features"] = mf

_ensure_assessment_features()

# ---------------- Project modules
from accident_triage import analyze_accident_image
from assessment_agent import assess
from clinicalbert_infer import ClinicalBERTScorer

# ---------------- Device / checkpoints logs
def _device_name() -> str:
    try:
        import torch
        if os.getenv("FORCE_CPU", "").strip().lower() in {"1","true","yes"}:
            return "cpu (FORCE_CPU)"
        return f"cuda:0 ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"

print(f"[INFO] Inference device: {_device_name()}")

def _cnn_checkpoint_available() -> bool:
    ckpt = os.getenv("ACCIDENT_CNN_CKPT")
    if not ckpt: return False
    p = pathlib.Path(ckpt)
    if p.is_file(): return True
    if p.is_dir():  return (p / "best.pt").exists()
    return False

USE_CNN_DEFAULT = _cnn_checkpoint_available()

_ckpt_txt = os.getenv("CLINICALBERT_CKPT")
if _ckpt_txt and os.path.exists(_ckpt_txt):
    print(f"[INFO] ClinicalBERT checkpoint: { _ckpt_txt }")
else:
    print("[INFO] No CLINICALBERT_CKPT set or path invalid — using base Bio_ClinicalBERT")

_cnn_ckpt = os.getenv("ACCIDENT_CNN_CKPT")
if USE_CNN_DEFAULT:
    print(f"[INFO] EfficientNet CNN checkpoint detected: { _cnn_ckpt }")
else:
    note = "(unset)" if not _cnn_ckpt else f"(not found: { _cnn_ckpt })"
    print(f"[INFO] EfficientNet CNN disabled by default {note}")

# ---------------- FastAPI app
app = FastAPI(title="Disaster/Accident Triage API", version="1.3")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ALLOW_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- Config expected by assess() (legacy/fusion mode)
DEFAULT_CFG = {
    "thresholds": {
        "spo2":  {"yellow": 92.0, "red": 88.0},
        "sbp":   {"yellow": 100.0, "red": 80.0},
        "rr":    {"yellow": 22.0, "orange": 30.0},
        "temp":  {"yellow_high": 38.0, "orange_high": 39.5, "orange_low": 35.0},
        "gcs":   {"yellow": 13.0, "red": 9.0},
    },
    "weights": {
        "spo2": 3.0, "sbp": 2.5, "rr": 1.5, "temp": 1.0, "gcs": 3.5, "hr": 0.5,
        "symptom_keywords": 3.0,
        "accident_bleeding": 3.0,
        "age_elderly": 1.0,
    },
    "keyword_buckets": {
        "red":    ["unconscious", "no pulse", "severe bleeding", "gasping", "cyanosis"],
        "orange": ["chest pain", "shortness of breath", "confusion", "fainting", "seizure"],
        "yellow": ["fever", "vomiting", "dizziness", "moderate pain", "wheezing"],
    },
    "care_suggestions": {
        "low_spo2": "Provide oxygen if available; monitor SpO₂ continuously.",
        "hypotension": "Lay patient supine, elevate legs; consider fluids as per protocol.",
        "resp_distress": "Position of comfort, airway support; prepare for escalation.",
        "hyperthermia": "Cooling measures; monitor temperature frequently.",
        "hypothermia": "Warm environment, blankets; avoid rapid rewarming in severe cases.",
        "severe_bleeding": "Apply firm direct pressure; consider tourniquet if trained.",
    }
}

# ---------------- Utilities
def _to_bool(val: Any, default: bool) -> bool:
    if val is None: return default
    if isinstance(val, bool): return val
    return str(val).strip().lower() in {"1","true","yes","y","on"}

def _score_with_model(text: str) -> Dict[str, Any]:
    sc = ClinicalBERTScorer()
    return sc.score_text(text)

def _vitals_to_text(v: Dict[str, Any]) -> str:
    """Turn structured vitals into a compact, deterministic string for BERT."""
    if not v:
        return ""
    # keep key order stable for training/inference parity
    fields = [
        ("spo2",  lambda x: f"SpO2 {x}%"),
        ("sbp",   lambda x: f"SBP {x} mmHg"),
        ("rr",    lambda x: f"RR {x}/min"),
        ("temp",  lambda x: f"Temp {x} C"),
        ("gcs",   lambda x: f"GCS {x}"),
        ("hr",    lambda x: f"HR {x}/min"),
    ]
    parts = []
    for k, fmt in fields:
        val = v.get(k)
        if val not in (None, "", "null"):
            parts.append(fmt(val))
    return ("Vitals: " + ", ".join(parts)) if parts else ""

# ---------------- Routes
@app.get("/health")
def health():
    return {
        "ok": True,
        "device": _device_name(),
        "clinicalbert_ckpt": os.getenv("CLINICALBERT_CKPT"),
        "cnn_ckpt": os.getenv("ACCIDENT_CNN_CKPT"),
        "cnn_enabled_by_default": USE_CNN_DEFAULT,
    }

@app.post("/debug_bert")
async def debug_bert(request: Request):
    try:
        data = await request.json()
        text = data.get("text") or ""
        m = _score_with_model(text)
        pairs_str = ", ".join(f"{lab}={prob:.2f}" for lab, prob in m["pairs"])
        return {
            "pred": m["pred"],
            "pairs": m["pairs"],
            "display": f"{m['pred']} ({pairs_str})"
        }
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/analyze")
async def analyze(request: Request):
    try:
        ctype = (request.headers.get("content-type") or "").lower()

        # ---------- JSON branch ----------
        if "application/json" in ctype:
            data = await request.json()
            vitals = data.get("vitals") or {}
            sym_txt = (data.get("symptoms_text") or "").strip()
            hist_txt = (data.get("history_text") or "").strip()
            age_in  = data.get("age")

            blur = _to_bool(data.get("blur_faces"), True)
            usecnn = _to_bool(data.get("use_cnn"), USE_CNN_DEFAULT)
            model_only_flag = _to_bool(data.get("model_only"), False)

            img_b64 = data.get("image_base64")
            img_bytes = base64.b64decode(img_b64.split(",")[-1]) if img_b64 else None

        # ---------- multipart/form-data branch ----------
        elif "multipart/form-data" in ctype:
            form = await request.form()
            up: UploadFile | None = form.get("file")
            img_bytes = await up.read() if (up and hasattr(up, "read")) else None

            vitals_json = form.get("vitals_json")
            vitals = json.loads(vitals_json) if vitals_json else {}

            sym_txt = (form.get("symptoms_text") or "").strip()
            hist_txt = (form.get("history_text") or "").strip()

            age_val = form.get("age")
            age_in = int(age_val) if (age_val not in (None, "", "null")) else None

            blur = _to_bool(form.get("blur_faces"), True)
            usecnn = _to_bool(form.get("use_cnn"), USE_CNN_DEFAULT)
            model_only_flag = _to_bool(form.get("model_only"), False)

        else:
            return JSONResponse({"error": f"Unsupported Content-Type: {ctype}"}, status_code=415)

        # Query override (?model_only=1)
        if "model_only=1" in (request.url.query or ""):
            model_only_flag = True

        # Env override
        if os.getenv("TRIAGE_DECIDER", "").strip().lower() == "model":
            model_only_flag = True

        # ---------- Optional accident image analysis ----------
        accident: Dict[str, Any] | None = None
        preview_b64: Optional[str] = None
        faces_blurred = 0
        cnn_meta: Optional[Dict[str, Any]] = None
        if img_bytes is not None and usecnn:
            img_out = analyze_accident_image(
                img_bytes,
                blur_faces=blur,
                checkpoint=os.getenv("ACCIDENT_CNN_CKPT")
            )
            accident = {
                "red_area_ratio":   img_out["bleeding"]["red_area_ratio"],
                "largest_red_bbox": img_out["bleeding"]["largest_red_bbox"],
                "largest_red_area": img_out["bleeding"]["largest_red_area"],
            }
            preview_b64 = img_out.get("preview_jpeg_base64")
            faces_blurred = img_out.get("faces_blurred", 0)
            cnn_meta = img_out.get("cnn")

        # ---------- Decide path ----------
        # MODEL-ONLY: bypass rules, return BERT decision
        if model_only_flag:
            vit_txt = _vitals_to_text(vitals)
            pieces = [sym_txt, hist_txt, vit_txt]
            concat_text = " | ".join([p for p in pieces if p]).strip()
            m = _score_with_model(concat_text)
            pairs_str = ", ".join(f"{lab}={prob:.2f}" for lab, prob in m["pairs"])
            return JSONResponse({
                "triage_tag": m["pred"],
                "explanation": {"source": "model_only", "pairs": m["pairs"], "display": f"{m['pred']} ({pairs_str})"},
                "clinicalbert": m,
                "care_suggestions": None,
                "image_preview_base64": preview_b64,
                "faces_blurred": faces_blurred,
                "cnn": cnn_meta,
                "accident_metrics": accident,
            })

        # ---------- Legacy/fusion path (kept for backwards-compat) ----------
        # NOTE: This path still uses rules+keywords; enable only if TRIAGE_DECIDER != model.
        cfg = DEFAULT_CFG
        payload = {
            "vitals": vitals or {},
            "symptoms_text": sym_txt,
            "history_text": hist_txt,
            "age": age_in,
            "accident": accident,  # correct key name for assess(...)
        }
        result = assess(payload, cfg)

        return JSONResponse({
            "triage_tag": result["triage_tag"],
            "explanation": result["explanation"],
            "clinicalbert": result.get("clinicalbert"),
            "care_suggestions": result.get("care_suggestions_draft"),
            "image_preview_base64": preview_b64,
            "faces_blurred": faces_blurred,
            "cnn": cnn_meta,
            "accident_metrics": accident,
        })

    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)

if __name__ == "__main__":
    import uvicorn
    print("[INFO] Starting Uvicorn server at http://127.0.0.1:8000")
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)