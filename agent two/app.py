#!/usr/bin/env python3
import os, sys, base64, types, pathlib
from typing import Optional, Dict, Any, List

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# ========== Optional fallback for missing `assessment_features` ==========
def _ensure_assessment_features():
    try:
        import assessment_features  # noqa
        return
    except Exception:
        pass

    mf = types.ModuleType("assessment_features")

    def extract_vital_flags(vitals: Dict[str, Any], thresholds: Dict[str, Dict[str, float]]):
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

        flags: List = []
        scores: Dict[str, float] = {}

        spo2 = vals["spo2"]; sbp = vals["sbp"]; rr = vals["rr"]; temp = vals["temp"]; gcs = vals["gcs"]; hr = vals["hr"]

        # SpO2
        if spo2 is not None:
            if spo2 < thresholds["spo2"]["red"]:
                flags.append(("red", f"Very low SpO₂ ({spo2})")); scores["spo2_red"] = 2.0
            elif spo2 < thresholds["spo2"]["yellow"]:
                flags.append(("yellow", f"Low SpO₂ ({spo2})"));   scores["spo2_yellow"] = 1.0

        # SBP
        if sbp is not None:
            if sbp < thresholds["sbp"]["red"]:
                flags.append(("red", f"Very low SBP ({sbp})")); scores["sbp_red"] = 2.0
            elif sbp < thresholds["sbp"]["yellow"]:
                flags.append(("yellow", f"Low SBP ({sbp})"));   scores["sbp_yellow"] = 1.0

        # RR
        if rr is not None:
            if rr >= thresholds["rr"]["orange"]:
                flags.append(("orange", f"Tachypnea RR={rr}")); scores["rr_orange"] = 1.5
            elif rr >= thresholds["rr"]["yellow"]:
                flags.append(("yellow", f"Elevated RR={rr}"));  scores["rr_yellow"] = 1.0

        # Temp
        if temp is not None:
            if temp >= thresholds["temp"]["orange_high"]:
                flags.append(("orange", f"Hyperthermia {temp}°C")); scores["temp_orange_high"] = 1.5
            elif temp >= thresholds["temp"]["yellow_high"]:
                flags.append(("yellow", f"Fever {temp}°C"));        scores["temp_yellow_high"] = 1.0
            if temp <= thresholds["temp"]["orange_low"]:
                flags.append(("orange", f"Hypothermia {temp}°C"));  scores["temp_orange_low"] = 1.5

        # GCS
        if gcs is not None:
            if gcs < 9:
                flags.append(("red", f"GCS<9 ({gcs})"));     scores["gcs_red"] = 2.0
            elif gcs < 13:
                flags.append(("orange", f"GCS<13 ({gcs})")); scores["gcs_orange"] = 1.5

        # HR (optional)
        if hr is not None:
            if hr >= 130:
                flags.append(("yellow", f"Tachycardia HR={hr}")); scores["hr_yellow"] = 0.5
            elif hr <= 40:
                flags.append(("yellow", f"Bradycardia HR={hr}"));  scores["hr_yellow2"] = 0.5

        return {"values": vals, "scores": scores, "flags": flags}

    def keyword_severity(text: str, buckets: Dict[str, List[str]]):
        tl = (text or "").lower()
        hits = {"red": [], "orange": [], "yellow": []}
        for lvl, words in buckets.items():
            for w in words:
                if w in tl: hits[lvl].append(w)
        return hits

    mf.extract_vital_flags = extract_vital_flags
    mf.keyword_severity = keyword_severity
    sys.modules["assessment_features"] = mf

_ensure_assessment_features()

# ========== Import your project modules ==========
from accident_triage import analyze_accident_image  # image pipeline
from assessment_agent import assess                 # fusion triage (vitals + text + image)

# ======== Startup logging / auto-defaults for checkpoints ========
def _cnn_checkpoint_available() -> bool:
    ckpt = os.getenv("ACCIDENT_CNN_CKPT")
    if not ckpt: return False
    p = pathlib.Path(ckpt)
    if p.is_file(): return True
    if p.is_dir():  return (p / "best.pt").exists()
    return False

USE_CNN_DEFAULT = _cnn_checkpoint_available()

# Log which ClinicalBERT we intend to use
_ckpt_txt = os.getenv("CLINICALBERT_CKPT")
if _ckpt_txt and os.path.exists(_ckpt_txt):
    print(f"[INFO] ClinicalBERT checkpoint: { _ckpt_txt }")
else:
    print("[INFO] No CLINICALBERT_CKPT set or path invalid — using base Bio_ClinicalBERT")

# Log CNN state
_cnn_ckpt = os.getenv("ACCIDENT_CNN_CKPT")
if USE_CNN_DEFAULT:
    print(f"[INFO] EfficientNet CNN checkpoint detected: { _cnn_ckpt }")
else:
    note = "(unset)" if not _cnn_ckpt else f"(not found: { _cnn_ckpt })"
    print(f"[INFO] EfficientNet CNN disabled by default {note}")

# ========== FastAPI app ==========
app = FastAPI(title="Disaster/Accident Triage API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ALLOW_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ========== Config expected by assess() ==========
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
        "moderate_bleeding": "Direct pressure with clean dressing; reassess frequently.",
        "neuro_impair": "Frequent neuro checks; consider C-spine precautions.",
    },
}

# ========== Request models ==========
class Vitals(BaseModel):
    spo2: Optional[float] = None
    sbp: Optional[float] = None
    rr: Optional[float] = None
    temp: Optional[float] = None
    gcs: Optional[float] = None
    hr: Optional[float] = None

class AnalyzeRequest(BaseModel):
    vitals: Optional[Vitals] = None
    symptoms_text: Optional[str] = ""
    history_text: Optional[str] = ""
    age: Optional[int] = None
    image_base64: Optional[str] = None
    blur_faces: Optional[bool] = True
    use_cnn: Optional[bool] = None  # default decided at runtime

# ========== Helpers ==========
def _b64_to_bytes(b64str: str) -> bytes:
    if not b64str: return b""
    if "," in b64str and "base64" in b64str[:64].lower():
        b64str = b64str.split(",", 1)[1]
    return base64.b64decode(b64str.encode("ascii"))

# ========== Routes ==========
@app.get("/health")
def health():
    # Echo which models are active
    return {
        "ok": True,
        "clinicalbert_ckpt": os.getenv("CLINICALBERT_CKPT"),
        "cnn_ckpt": os.getenv("ACCIDENT_CNN_CKPT"),
        "cnn_enabled_by_default": USE_CNN_DEFAULT,
    }

@app.post("/analyze")
async def analyze(
    body: Optional[AnalyzeRequest] = None,
    file: Optional[UploadFile] = File(default=None),
    vitals_json: Optional[str] = Form(default=None),
    symptoms_text: Optional[str] = Form(default=None),
    history_text: Optional[str] = Form(default=None),
    age: Optional[int] = Form(default=None),
    blur_faces: Optional[bool] = Form(default=True),
    use_cnn: Optional[bool] = Form(default=None),
):
    try:
        # Normalize inputs (JSON OR multipart)
        if body is not None:
            vitals = (body.vitals.dict() if body.vitals else {})
            sym_txt = body.symptoms_text or ""
            hist_txt = body.history_text or ""
            age_in = body.age
            blur = True if body.blur_faces is None else bool(body.blur_faces)
            usecnn = USE_CNN_DEFAULT if body.use_cnn is None else bool(body.use_cnn)
            img_bytes = _b64_to_bytes(body.image_base64) if body.image_base64 else None
        else:
            import json as _json
            vitals = _json.loads(vitals_json) if vitals_json else {}
            sym_txt = symptoms_text or ""
            hist_txt = history_text or ""
            age_in = age
            blur = bool(blur_faces)
            usecnn = USE_CNN_DEFAULT if use_cnn is None else bool(use_cnn)
            img_bytes = await file.read() if file is not None else None

        # Image pipeline (optional)
        accident = {}
        preview_b64 = None
        faces_blurred = 0
        cnn_meta = None
        if img_bytes:
            img_out = analyze_accident_image(img_bytes, blur_faces=blur, use_cnn=usecnn)
            accident = {
                "red_area_ratio":   img_out["bleeding"]["red_area_ratio"],
                "largest_red_bbox": img_out["bleeding"]["largest_red_bbox"],
                "largest_red_area": img_out["bleeding"]["largest_red_area"],
            }
            preview_b64 = img_out.get("preview_jpeg_base64")
            faces_blurred = img_out.get("faces_blurred", 0)
            cnn_meta = img_out.get("cnn")

        # Fusion assessment
        payload = {
            "vitals": vitals or {},
            "symptoms_text": sym_txt,
            "history_text": hist_txt,
            "age": age_in,
            "accident": accident,
        }
        result = assess(payload, DEFAULT_CFG)

        return JSONResponse({
            "triage_tag": result.get("triage_tag"),
            "explanation": result.get("explanation"),
            "care_suggestions": result.get("care_suggestions_draft"),
            "image_preview_base64": preview_b64,
            "faces_blurred": faces_blurred,
            "cnn": cnn_meta,
            "accident_metrics": accident,
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

if __name__ == "__main__":
    # Running via: python app.py
    import uvicorn
    print("[INFO] Starting Uvicorn server at http://127.0.0.1:8000")
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)