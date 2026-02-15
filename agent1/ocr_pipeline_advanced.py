import os
from typing import Dict
import numpy as np
import cv2

from ocr_pipeline import pdf_bytes_to_images, image_bytes_to_cv2  # reuse helpers
from craft_wrapper import CraftDetector
from trocr_recognizer import TrOCRRecognizer

def ocr_document_advanced(file_bytes: bytes, content_type: str, device: str = None, variant: str = "printed") -> Dict:
    """Advanced OCR: CRAFT detection + TrOCR recognition.
    variant = "printed" or "handwritten"
    """
    device = device or os.getenv("OCR_DEVICE", "cpu")
    detector = CraftDetector(device=device)
    recognizer = TrOCRRecognizer(device=device, variant=variant)

    def run_on_image(img_bgr: np.ndarray):
        boxes, polys = detector.detect(img_bgr)
        blocks = recognizer.recognize_boxes(img_bgr, boxes if len(boxes) else polys)
        full_text = " ".join([b["text"] for b in blocks if b.get("text")])
        return {"text": full_text, "blocks": blocks}

    pages = []
    meta = {"engine": f"CRAFT+TrOCR({variant})", "device": device}
    if "pdf" in (content_type or "").lower() or file_bytes[:4] == b"%PDF":
        images = pdf_bytes_to_images(file_bytes, dpi=300)
        for img in images:
            pages.append(run_on_image(img))
    else:
        img = image_bytes_to_cv2(file_bytes)
        pages.append(run_on_image(img))
    return {"pages": pages, "meta": meta}
