import os
from typing import List, Dict
import numpy as np
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import torch
import cv2

DEFAULT_PRINTED = os.getenv("TROCR_PRINTED_MODEL", "microsoft/trocr-base-printed")
DEFAULT_HAND = os.getenv("TROCR_HAND_MODEL", "microsoft/trocr-base-handwritten")

class TrOCRRecognizer:
    def __init__(self, device: str = "cpu", variant: str = "printed"):
        self.device = torch.device(device)
        model_name = DEFAULT_PRINTED if variant == "printed" else DEFAULT_HAND
        self.processor = TrOCRProcessor.from_pretrained(model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def recognize_boxes(self, image_bgr: np.ndarray, boxes: np.ndarray) -> List[Dict]:
        """Recognize text inside each polygon/box. boxes: (N, 4, 2)"""
        results = []
        for pts in boxes:
            x_min = int(np.min(pts[:,0])); y_min = int(np.min(pts[:,1]))
            x_max = int(np.max(pts[:,0])); y_max = int(np.max(pts[:,1]))
            # padding
            pad = 2
            x0, y0 = max(0, x_min-pad), max(0, y_min-pad)
            x1, y1 = min(image_bgr.shape[1], x_max+pad), min(image_bgr.shape[0], y_max+pad)
            crop = image_bgr[y0:y1, x0:x1]
            if crop.size == 0:
                results.append({"bbox":[x0,y0,x1-x0,y1-y0], "text":"", "conf":0.0})
                continue
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            pixel_values = self.processor(images=rgb, return_tensors="pt").pixel_values.to(self.device)
            generated_ids = self.model.generate(pixel_values, max_new_tokens=64)
            txt = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            # TrOCR doesn't give a per-word confidence; we return a placeholder
            results.append({"bbox":[x0,y0,x1-x0,y1-y0], "text":txt, "conf":None})
        return results
