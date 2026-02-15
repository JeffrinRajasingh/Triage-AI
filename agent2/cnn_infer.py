
import os
import torch
from typing import Dict, Any
from PIL import Image
import numpy as np
import cv2

from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

TRIAGE_LABELS = ["Green","Yellow","Orange","Red"]
LABEL2IDX = {l:i for i,l in enumerate(TRIAGE_LABELS)}

def _device():
    want = os.getenv("OCR_DEVICE","cpu").lower()
    if want == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

class AccidentCNN:
    """
    EfficientNet-B0 classifier for accident images -> triage class.
    Expects a fine-tuned checkpoint directory or .pt file.
    If no checkpoint provided/env, uses ImageNet weights + randomly init head (not useful until fine-tuned).
    """
    def __init__(self, ckpt: str = None, device: str = None):
        self.device = torch.device(device) if device else _device()
        self.ckpt = ckpt or os.getenv("ACCIDENT_CNN_CKPT")
        base = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        in_features = base.classifier[1].in_features
        base.classifier[1] = torch.nn.Linear(in_features, len(TRIAGE_LABELS))
        self.model = base.to(self.device)

        if self.ckpt:
            if os.path.isdir(self.ckpt):
                # look for pytorch_model.bin or best.pt
                pt = os.path.join(self.ckpt, "best.pt")
                if os.path.exists(pt):
                    self.model.load_state_dict(torch.load(pt, map_location=self.device))
            elif os.path.isfile(self.ckpt):
                self.model.load_state_dict(torch.load(self.ckpt, map_location=self.device))
        self.model.eval()

        self.tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((224,224), antialias=True),
            transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])

    @torch.no_grad()
    def predict(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        # Convert BGR (cv2) to RGB PIL
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        x = self.tf(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        logits = self.model(x)
        probs = torch.softmax(logits, dim=-1).squeeze(0).detach().cpu().tolist()
        idx = int(torch.argmax(logits, dim=-1).item())
        return {"probs": probs, "pred": TRIAGE_LABELS[idx]}
