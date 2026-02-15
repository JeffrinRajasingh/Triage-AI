import os
from flask import Flask, request, jsonify
from dotenv import load_dotenv
from ocr_pipeline import ocr_document
from ocr_pipeline_advanced import ocr_document_advanced
from accident_triage import analyze_accident_image

load_dotenv()
app = Flask(__name__)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/intake/report")
def intake_report():
    """
    Accepts multipart/form-data with 'file' (PDF or image).
    Optional query params:
      - engine=tesseract (default) | advanced | handwritten
      - device=cpu|cuda
    """
    if "file" not in request.files:
        return jsonify({"error": "missing file"}), 400
    f = request.files["file"]
    content = f.read()
    content_type = f.mimetype or f.content_type or ""

    engine = (request.args.get("engine") or "tesseract").lower()
    device = request.args.get("device")

    try:
        if engine in ("advanced", "handwritten"):
            variant = "handwritten" if engine == "handwritten" else "printed"
            result = ocr_document_advanced(content, content_type, device=device, variant=variant)
        else:
            result = ocr_document(content, content_type)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.post("/intake/accident-image")
def intake_accident_image():
    """
    Accepts multipart/form-data with 'file' (accident photo).
    Optional query params:
      - blur_faces=true|false (default: true) to protect privacy in the preview.
    Returns: image-only, heuristic triage suggestion + quality/bleeding metrics.
    """
    if "file" not in request.files:
        return jsonify({"error": "missing file"}), 400
    f = request.files["file"]
    content = f.read()
    blur_faces = (request.args.get("blur_faces", "true").lower() != "false")
    try:
        result = analyze_accident_image(content, blur_faces=blur_faces)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)