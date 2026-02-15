
import os
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

LABELS = ["Green","Yellow","Orange","Red"]  # index order for training/inference

def get_device():
    wanted = os.getenv("OCR_DEVICE") or "cpu"
    if wanted.lower() == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

class ClinicalBERTScorer:
    """
    Loads a ClinicalBERT classification head fine-tuned to predict triage class
    from free-text (symptoms/history/OCR snippets).
    """
    def __init__(self, model_ckpt: str = None, device: str = None):
        self.device = torch.device(device) if device else get_device()
        self.base_model = os.getenv("CLINICALBERT_BASE", "emilyalsentzer/Bio_ClinicalBERT")
        self.model_ckpt = model_ckpt or os.getenv("CLINICALBERT_CKPT")  # local dir or HF id with head
        if self.model_ckpt and os.path.exists(self.model_ckpt):
            # Load fine-tuned head
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_ckpt)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_ckpt).to(self.device)
        else:
            # Load base model; logits will be random until fine-tuned
            self.tokenizer = AutoTokenizer.from_pretrained(self.base_model)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.base_model, num_labels=len(LABELS)).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def score_text(self, text: str, max_length: int = 384):
        """
        Returns {"probs": [..Green..Yellow..Orange..Red..], "pred": label}
        """
        if not text or not text.strip():
            return {"probs": [0.0,0.0,0.0,0.0], "pred": "Green"}
        enc = self.tokenizer(text, truncation=True, padding="max_length", max_length=max_length, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        logits = self.model(**enc).logits.squeeze(0)
        probs = torch.softmax(logits, dim=-1).detach().cpu().tolist()
        idx = int(torch.argmax(logits).item())
        return {"probs": probs, "pred": LABELS[idx]}
