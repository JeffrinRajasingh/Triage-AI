#!/usr/bin/env python3
import base64
import json
import requests
import streamlit as st

st.set_page_config(page_title="Agent 2 Triage Tester", page_icon="🩺", layout="centered")

# ---------------- Sidebar: API config & health ----------------
st.sidebar.header("API Settings")
api_base = st.sidebar.text_input("FastAPI base URL", value="http://127.0.0.1:8000")
analyze_url = api_base.rstrip("/") + "/analyze"
health_url = api_base.rstrip("/") + "/health"

col_a, col_b = st.sidebar.columns([1, 1])
with col_a:
    if st.button("Check Health", use_container_width=True):
        try:
            r = requests.get(health_url, timeout=10)
            if r.ok:
                st.sidebar.success("✅ Health OK")
                st.sidebar.json(r.json())
            else:
                st.sidebar.error(f"Health {r.status_code}")
                st.sidebar.write(r.text)
        except Exception as e:
            st.sidebar.error(f"Health check failed: {e}")

with col_b:
    show_raw = st.toggle("Show raw JSON", value=False)

st.sidebar.divider()
st.sidebar.caption(
    "Tip: Ensure your server is running:\n"
    "`$env:CLINICALBERT_CKPT=...; python app.py`"
)

# ---------------- Main: Inputs ----------------
st.title("🩺 Agent 2 — Triage Tester (Streamlit)")
st.caption("Send vitals + text (and optionally an image) to your FastAPI `/analyze` endpoint.")

# Text inputs
symptoms_text = st.text_area("Symptoms / Observations", height=120, placeholder="e.g., severe bleeding, chest pain, labored breathing")
history_text = st.text_area("History (optional)", height=80, placeholder="e.g., Hypertension, DM")

# Vitals
st.subheader("Vitals")
c1, c2, c3 = st.columns(3)
with c1:
    spo2 = st.number_input("SpO₂ (%)", min_value=0.0, max_value=100.0, value=92.0, step=0.5)
    rr = st.number_input("RR (breaths/min)", min_value=0.0, max_value=80.0, value=20.0, step=1.0)
with c2:
    sbp = st.number_input("SBP (mmHg)", min_value=0.0, max_value=250.0, value=110.0, step=1.0)
    temp = st.number_input("Temp (°C)", min_value=25.0, max_value=45.0, value=37.0, step=0.1, format="%.1f")
with c3:
    gcs = st.number_input("GCS", min_value=3.0, max_value=15.0, value=15.0, step=1.0)
    hr = st.number_input("HR (bpm, optional)", min_value=0.0, max_value=250.0, value=80.0, step=1.0)

# Demographics
age = st.number_input("Age (years)", min_value=0, max_value=120, value=40, step=1)

# Image & options
st.subheader("Image (optional)")
image_file = st.file_uploader("Upload a photo (JPG/PNG)", type=["jpg", "jpeg", "png"])
blur_faces = st.checkbox("Blur faces", value=True)

st.subheader("Model Options")
use_cnn = st.checkbox("Use CNN if available", value=True,
                      help="Your app auto-disables CNN if no checkpoint; this flag is sent only if you upload an image.")

# ---------------- Helper to call API ----------------
def call_api(analyze_url: str,
             vitals: dict,
             symptoms_text: str,
             history_text: str,
             age: int | None,
             image_file,
             blur_faces: bool,
             use_cnn: bool):
    # If there's an image → multipart; otherwise → JSON
    if image_file is not None:
        files = {"file": (image_file.name, image_file.getvalue(), image_file.type)}
        data = {
            "vitals_json": json.dumps(vitals),
            "symptoms_text": symptoms_text,
            "history_text": history_text,
            "age": str(age) if age is not None else "",
            "blur_faces": str(blur_faces).lower(),
            "use_cnn": str(use_cnn).lower(),
        }
        r = requests.post(analyze_url, files=files, data=data, timeout=120)
    else:
        body = {
            "vitals": vitals,
            "symptoms_text": symptoms_text,
            "history_text": history_text,
            "age": age,
            # If no image, skip use_cnn; your app will auto-decide from checkpoint
        }
        r = requests.post(analyze_url, json=body, timeout=120)
    return r

# ---------------- Send & render ----------------
st.divider()
if st.button("Analyze", type="primary", use_container_width=True):
    vitals = {
        "spo2": float(spo2) if spo2 else None,
        "sbp": float(sbp) if sbp else None,
        "rr": float(rr) if rr else None,
        "temp": float(temp) if temp else None,
        "gcs": float(gcs) if gcs else None,
        "hr": float(hr) if hr else None,
    }
    try:
        resp = call_api(analyze_url, vitals, symptoms_text, history_text, int(age), image_file, blur_faces, use_cnn)
        if not resp.ok:
            st.error(f"Server returned {resp.status_code}")
            with st.expander("Response text"):
                st.code(resp.text)
        else:
            out = resp.json()
            st.success(f"Triage: **{out.get('triage_tag', 'N/A')}**")

            col1, col2 = st.columns([1, 1])
            with col1:
                st.subheader("Explanation")
                st.code(json.dumps(out.get("explanation", {}), indent=2))

            with col2:
                st.subheader("Care Suggestions")
                sugg = out.get("care_suggestions", [])
                if not sugg:
                    st.write("—")
                else:
                    for s in sugg:
                        st.write(f"• {s}")

            # Preview image if available
            b64 = out.get("image_preview_base64")
            if b64:
                st.subheader("Preview")
                st.image(base64.b64decode(b64), caption="Faces blurred + bleed overlay", use_column_width=True)

            if show_raw:
                st.subheader("Raw Response JSON")
                st.code(json.dumps(out, indent=2))
    except Exception as e:
        st.error(f"Request failed: {e}")