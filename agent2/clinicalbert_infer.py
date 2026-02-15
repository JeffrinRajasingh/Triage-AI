#!/usr/bin/env python3
import os
from pathlib import Path
from typing import Dict, Any, List, Tuple
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

DEFAULT_LABELS = ["Green", "Yellow", "Orange", "Red", "Black"]

def _resolve_device() -> torch.device:
    if os.getenv("FORCE_CPU", "").strip().lower() in {"1","true","yes"}:
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _looks_like_local_dir(s: str) -> bool:
    try:
        p = Path(s)
        return p.exists() and p.is_dir()
    except Exception:
        return False

def _labels_from_config(cfg) -> List[str]:
    # Try to read id2label in 0..num_labels-1 order; else None
    try:
        out = []
        for i in range(cfg.num_labels):
            if isinstance(cfg.id2label, dict):
                out.append(cfg.id2label.get(i) or cfg.id2label.get(str(i)))
            else:
                out.append(None)
        if all(isinstance(x, str) and x for x in out):
            return out
    except Exception:
        pass
    return []

def _assert_five_class_head(labels: List[str], num_labels: int, ckpt: str):
    # Require exactly 5 labels that match DEFAULT_LABELS (order matters).
    if num_labels != 5:
        raise RuntimeError(
            f"[FATAL] Checkpoint '{ckpt}' has num_labels={num_labels}, expected 5. "
            "You are likely loading the base Bio_ClinicalBERT (no triage head). "
            "Point CLINICALBERT_CKPT to your fine-tuned folder or Hub repo."
        )
    # If id2label missing or wrong, still block to avoid silent mis-ordering
    if not labels:
        raise RuntimeError(
            f"[FATAL] Checkpoint '{ckpt}' has no valid id2label mapping. "
            "Re-train or re-save the model so config.json includes id2label/label2id."
        )
    if labels != DEFAULT_LABELS:
        raise RuntimeError(
            f"[FATAL] id2label in '{ckpt}' is {labels}, expected {DEFAULT_LABELS}. "
            "This prevents label-order mistakes. Fix your training save or remap id2label."
        )

class ClinicalBERTScorer:
    """
    Loads tokenizer+model once. Enforces a proper 5-class head with correct label order.
    """
    def __init__(self, ckpt: str | None = None, max_length: int = 192):
        self.device = _resolve_device()
        env_ckpt = (ckpt or os.getenv("CLINICALBERT_CKPT", "")).strip()
        base_fallback = os.getenv("CLINICALBERT_BASE", "emilyalsentzer/Bio_ClinicalBERT").strip() or "emilyalsentzer/Bio_ClinicalBERT"

        # Choose source: prefer valid local dir or provided hub repo; else fail hard.
        if not env_ckpt:
            raise RuntimeError(
                "[FATAL] CLINICALBERT_CKPT is not set. "
                "Set it to your fine-tuned checkpoint folder (or Hub repo) before running inference."
            )
        self.ckpt = env_ckpt
        src_desc = f"local dir: {self.ckpt}" if _looks_like_local_dir(self.ckpt) else f"hub repo: {self.ckpt}"

        print(f"[INFO] Loading ClinicalBERT from {src_desc} on {self.device}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.ckpt, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.ckpt).to(self.device).eval()

        # Validate labels/num_labels strictly to avoid silent base-model loads.
        labels = _labels_from_config(self.model.config)
        _assert_five_class_head(labels=labels, num_labels=self.model.config.num_labels, ckpt=self.ckpt)

        self.labels = labels  # guaranteed to be DEFAULT_LABELS in order
        print("[INFO] id2label:", getattr(self.model.config, "id2label", None))
        print("[INFO] labels (in order):", self.labels)

        # Extra hint if someone accidentally pointed at the base model
        if self.ckpt == base_fallback:
            print("[WARN] You are using the base model fallback. This is NOT fine-tuned. Expect garbage predictions.")

    @torch.no_grad()
    def score_text(self, text: str) -> Dict[str, Any]:
        text = (text or "").strip()
        if not text:
            zeros = [0.0] * len(self.labels)
            return {"labels": self.labels, "probs": zeros, "pred": self.labels[0],
                    "pairs": list(zip(self.labels, zeros)), "confidence": 0.0}

        enc = self.tokenizer(
            text, return_tensors="pt", truncation=True, padding=True, max_length=getattr(self, "max_length", 192)
        ).to(self.device)

        logits = self.model(**enc).logits
        probs_t = torch.softmax(logits, dim=-1)[0]
        pred_idx = int(probs_t.argmax().item())
        pred = self.labels[pred_idx]
        probs = probs_t.cpu().tolist()
        conf = float(probs[pred_idx])

        return {
            "labels": self.labels,
            "probs": probs,
            "pred": pred,
            "confidence": conf,
            "pairs": list(zip(self.labels, probs)),
        }