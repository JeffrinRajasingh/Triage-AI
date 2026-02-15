import cv2
import numpy as np
from typing import Dict, Any

def _decode_image(image_bytes: bytes):
    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Unsupported or corrupted image format.")
    return img

def _blur_faces(bgr, scaleFactor=1.1, minNeighbors=5, blur_kernel=(31,31)):
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=scaleFactor, minNeighbors=minNeighbors)
    out = bgr.copy()
    for (x,y,w,h) in faces:
        roi = out[y:y+h, x:x+w]
        roi = cv2.GaussianBlur(roi, blur_kernel, 0)
        out[y:y+h, x:x+w] = roi
    return out, faces.tolist() if len(faces)>0 else []

def _quality_metrics(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()      # focus metric
    brightness = float(np.mean(gray))
    h, w = gray.shape
    return {"resolution": {"width": int(w), "height": int(h)}, "brightness": brightness, "focus_var": float(lap_var)}

def _bleeding_estimate(bgr):
    """Estimate bleeding by detecting 'red' regions in HSV space (two hue bands) and computing area ratio.
       Returns mask ratio and largest red region bbox.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Red wraps around hue=0, so take two ranges
    lower1 = np.array([0, 70, 40]); upper1 = np.array([10, 255, 255])
    lower2 = np.array([170, 70, 40]); upper2 = np.array([180, 255, 255])
    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    mask = cv2.bitwise_or(mask1, mask2)

    # Clean up
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Compute ratio
    ratio = float(np.sum(mask > 0)) / float(mask.size)

    # Largest red contour bbox
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bbox = None
    area = 0
    if contours:
        c = max(contours, key=cv2.contourArea)
        x,y,w,h = cv2.boundingRect(c)
        bbox = [int(x), int(y), int(w), int(h)]
        area = int(cv2.contourArea(c))

    return {"red_area_ratio": ratio, "largest_red_bbox": bbox, "largest_red_area": area, "mask": mask}

def _encode_preview(bgr, mask=None, faces=None):
    preview = bgr.copy()
    if mask is not None:
        # Overlay mask edges in preview
        edges = cv2.Canny(mask, 50, 150)
        preview[edges > 0] = (0, 0, 255)
    if faces:
        for (x,y,w,h) in faces:
            cv2.rectangle(preview, (x,y), (x+w,y+h), (255, 255, 0), 2)
    _, buf = cv2.imencode(".jpg", preview)
    return buf.tobytes()

def _triage_from_image_only(bleed_ratio: float) -> Dict[str, Any]:
    # Heuristic thresholds (tune with data):
    # >= 8% red pixels -> RED (severe bleeding)
    # 3% - 8% -> ORANGE (moderate)
    # 1% - 3% -> YELLOW (minor)
    # < 1% -> GREEN (no obvious bleeding)
    if bleed_ratio >= 0.08:
        return {"tag": "Red", "reason": "High red-area ratio suggests severe bleeding"}
    elif bleed_ratio >= 0.03:
        return {"tag": "Orange", "reason": "Moderate red-area ratio suggests active bleeding"}
    elif bleed_ratio >= 0.01:
        return {"tag": "Yellow", "reason": "Small red-area ratio suggests minor bleeding"}
    else:
        return {"tag": "Green", "reason": "No obvious bleeding from image"}

def analyze_accident_image(image_bytes: bytes, blur_faces: bool = True) -> Dict[str, Any]:
    """Return sanitized preview, quality metrics, bleeding estimate, and an image-only triage suggestion.
       NOTE: This is a heuristic preview. Final triage must combine vitals, symptoms, and clinical exam.
    """
    img = _decode_image(image_bytes)
    sanitized = img
    faces = []
    if blur_faces:
        sanitized, faces = _blur_faces(img)

    qual = _quality_metrics(sanitized)
    bleed = _bleeding_estimate(sanitized)
    triage = _triage_from_image_only(bleed["red_area_ratio"])

    # Prepare previews
    mask = bleed["mask"]
    preview_bytes = _encode_preview(sanitized, mask=mask, faces=faces)

    return {
        "triage_suggestion": triage,
        "quality": qual,
        "bleeding": {
            "red_area_ratio": bleed["red_area_ratio"],
            "largest_red_bbox": bleed["largest_red_bbox"],
            "largest_red_area": bleed["largest_red_area"]
        },
        "faces_blurred": len(faces),
        "preview_jpeg_base64": base64.b64encode(preview_bytes).decode("ascii")
    }
