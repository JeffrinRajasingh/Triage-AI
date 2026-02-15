import os
import sys
from typing import List, Tuple
import numpy as np
import torch

# Expect the CRAFT-pytorch repo path in env (CLONE FROM: https://github.com/clovaai/CRAFT-pytorch)
# Example: export CRAFT_REPO_PATH=/opt/CRAFT-pytorch
CRAFT_REPO_PATH = os.getenv("CRAFT_REPO_PATH")
if CRAFT_REPO_PATH and CRAFT_REPO_PATH not in sys.path:
    sys.path.append(CRAFT_REPO_PATH)

try:
    from craft import CRAFT  # type: ignore
    from imgproc import resize_aspect_ratio, normalizeMeanVariance  # type: ignore
    from craft_utils import getDetBoxes, adjustResultCoordinates  # type: ignore
    import torch
    from collections import OrderedDict
except Exception as e:
    CRAFT = None
    resize_aspect_ratio = None
    normalizeMeanVariance = None
    getDetBoxes = None
    adjustResultCoordinates = None

def _copy_state_dict(state_dict):
    if list(state_dict.keys())[0].startswith("module"):
        new_state_dict = {k[7:]: v for k, v in state_dict.items()}
        return new_state_dict
    return state_dict

class CraftDetector:
    def __init__(self, device: str = "cpu"):
        if CRAFT is None:
            raise ImportError("CRAFT modules not found. Set CRAFT_REPO_PATH to your cloned CRAFT-pytorch repo.")
        self.device = torch.device(device)
        self.net = CRAFT()
        weights = os.getenv("CRAFT_WEIGHTS_PATH")
        if not weights or not os.path.exists(weights):
            raise FileNotFoundError("Set CRAFT_WEIGHTS_PATH to the pretrained CRAFT weight file (e.g., craft_mlt_25k.pth).")
        state = torch.load(weights, map_location=self.device)
        self.net.load_state_dict(_copy_state_dict(state))
        self.net.to(self.device)
        self.net.eval()

    @torch.no_grad()
    def detect(self, image_bgr: np.ndarray, text_threshold: float = 0.7, low_text: float = 0.4, link_threshold: float = 0.4) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (boxes, polys) where each is (N, 4, 2) float32 in image coordinates."""
        img_resized, target_ratio, _ = resize_aspect_ratio(image_bgr, 1280, interpolation=3)
        x = normalizeMeanVariance(img_resized)
        x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float().to(self.device)

        y, feature = self.net(x)
        score_text = y[0,:,:,0].cpu().data.numpy()
        score_link = y[0,:,:,1].cpu().data.numpy()

        boxes, polys = getDetBoxes(score_text, score_link, text_threshold, link_threshold, low_text)
        boxes = adjustResultCoordinates(boxes, 1/target_ratio, 1/target_ratio)
        polys = adjustResultCoordinates(polys, 1/target_ratio, 1/target_ratio)

        # Convert to np arrays of shape (N, 4, 2)
        def to_np(pts_list):
            arrs = []
            for pts in pts_list:
                if pts is None:  # sometimes polys contain None
                    continue
                arrs.append(np.array(pts).astype(np.float32))
            if not arrs:
                return np.zeros((0,4,2), dtype=np.float32)
            return np.stack(arrs, axis=0)
        return to_np(boxes), to_np(polys)
