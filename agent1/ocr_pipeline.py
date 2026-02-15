import io
import os
import cv2
import fitz  # PyMuPDF
import numpy as np
import pytesseract
from PIL import Image

# Optional: allow overriding tesseract path via env
_TESS_PATH = os.getenv("TESSERACT_CMD")
if _TESS_PATH:
    pytesseract.pytesseract.tesseract_cmd = _TESS_PATH

def _ensure_rgb(image_bgr: np.ndarray) -> np.ndarray:
    if len(image_bgr.shape) == 2:
        return cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

def pdf_bytes_to_images(pdf_bytes: bytes, dpi: int = 300) -> list:
    """Render a PDF (bytes) to a list of RGB numpy images at the given DPI."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    images = []
    for page in doc:
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        images.append(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return images

def image_bytes_to_cv2(image_bytes: bytes) -> np.ndarray:
    """Decode common image formats (jpg/png/webp/etc.) into an OpenCV BGR image."""
    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Unsupported or corrupted image format.")
    return img

def preprocess_for_ocr(bgr_img: np.ndarray) -> np.ndarray:
    """Lightweight preprocessing: grayscale -> denoise -> adaptive threshold -> deskew-ish."""
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
    thr = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY, 31, 10)
    # Attempt mild rotation correction using image moments
    coords = np.column_stack(np.where(thr == 0))
    angle = 0.0
    if coords.size > 0:
        rect = cv2.minAreaRect(coords)
        angle = rect[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
    (h, w) = thr.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(thr, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated

def ocr_with_tesseract(bgr_img: np.ndarray) -> dict:
    """Run Tesseract and return blocks with bounding boxes + confidences and full text."""
    rgb = _ensure_rgb(bgr_img)
    proc = preprocess_for_ocr(bgr_img)
    pil = Image.fromarray(proc)
    data = pytesseract.image_to_data(pil, output_type=pytesseract.Output.DICT)
    blocks = []
    lines = []
    for i in range(len(data["text"])):
        txt = data["text"][i]
        conf = data["conf"][i]
        if not txt or (isinstance(conf, str) and (conf == "" or conf == "-1")):
            continue
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        try:
            conf_val = float(conf)
        except Exception:
            conf_val = -1.0
        blocks.append({"bbox": [x, y, w, h], "text": txt, "conf": conf_val})
        lines.append(txt)
    full_text = " ".join(lines).strip()
    return {"text": full_text, "blocks": blocks}

def ocr_document(file_bytes: bytes, content_type: str) -> dict:
    """Top-level OCR entry. Detect if PDF or image, then run OCR per page.
    Returns: {"pages":[{"text":..., "blocks":[...]}], "meta":{...}}
    """
    pages = []
    meta = {"engine": "tesseract", "version": pytesseract.get_tesseract_version().__str__() if hasattr(pytesseract, "get_tesseract_version") else "unknown"}
    try:
        if "pdf" in (content_type or "").lower() or file_bytes[:4] == b"%PDF":
            images = pdf_bytes_to_images(file_bytes, dpi=300)
            for img in images:
                res = ocr_with_tesseract(img)
                pages.append(res)
        else:
            img = image_bytes_to_cv2(file_bytes)
            res = ocr_with_tesseract(img)
            pages.append(res)
    except Exception as e:
        return {"error": str(e), "pages": [], "meta": meta}
    return {"pages": pages, "meta": meta}
