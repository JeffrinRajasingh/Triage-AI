"""
Fine-tune ClinicalBERT for 5-class triage (Green, Yellow, Orange, Red, Black)
using **ONE** CSV only.

- Input: a single CSV containing at least a text column and a label column.
- Option A: Use an existing split column (values: train/val)
- Option B: If no split column is provided, perform a stratified train/val split
  from the single CSV with --val_ratio.

Example usages
--------------
# A) Single CSV + built-in split column (e.g., column named "split")
python train_clinicalbert_single_csv.py \
  --csv dataset_indian_practice.csv \
  --text_col text \
  --label_col label_india \
  --split_col split \
  --out_dir triage_model_india

# B) Single CSV, no split column -> stratified split with --val_ratio
python train_clinicalbert_single_csv.py \
  --csv dataset_indian_practice.csv \
  --text_col text \
  --label_col label_india \
  --val_ratio 0.2 \
  --out_dir triage_model_india
"""

import os
import argparse
from collections import Counter
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import evaluate

LABELS = ["Green", "Yellow", "Orange", "Red", "Black"]
label2id = {l: i for i, l in enumerate(LABELS)}
id2label = {i: l for l, i in label2id.items()}


def _normalize_labels(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    """Make sure labels are one of LABELS; drop rows that don't match."""
    def norm_label(x):
        s = str(x).strip().title()
        return s if s in LABELS else None

    out = df.copy()
    out[label_col] = out[label_col].apply(norm_label)
    out = out[out[label_col].notna()].copy()
    return out


def _split_single_csv(
    df: pd.DataFrame, label_col: str, val_ratio: float
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified split into train/validation using a single CSV."""
    try:
        from sklearn.model_selection import StratifiedShuffleSplit

        sss = StratifiedShuffleSplit(
            n_splits=1, test_size=max(0.01, min(0.9, val_ratio)), random_state=42
        )
        y = df[label_col]
        idx_train, idx_val = next(sss.split(df, y))
        tr = df.iloc[idx_train].reset_index(drop=True)
        va = df.iloc[idx_val].reset_index(drop=True)
        return tr, va
    except Exception:
        # Fallback: simple shuffle split
        shuffled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
        n_val = max(1, int(len(shuffled) * val_ratio))
        va = shuffled.iloc[:n_val].reset_index(drop=True)
        tr = shuffled.iloc[n_val:].reset_index(drop=True)
        return tr, va


def load_single_csv(
    csv_path: str,
    text_col: str = "text",
    label_col: str = "label",
    split_col: Optional[str] = None,
    val_ratio: float = 0.2,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load ONE CSV and produce (train_df, val_df).

    If split_col is provided, use it to separate rows into train/val.
    Otherwise, do a stratified split with val_ratio.
    """
    df = pd.read_csv(csv_path)
    df = _normalize_labels(df, label_col)

    if split_col and split_col in df.columns:
        split_vals = df[split_col].astype(str).str.lower()
        tr = df[split_vals.isin(["train", "tr", "training"])].copy()
        va = df[split_vals.isin(["val", "valid", "validation", "dev"])].copy()
        if tr.empty or va.empty:
            raise ValueError(
                f"Split column '{split_col}' found, but train/val partitions look empty."
            )
        return tr, va

    # No split column -> stratified split from the single CSV
    return _split_single_csv(df, label_col, val_ratio)


def make_hf_dataset(
    tr: pd.DataFrame, va: pd.DataFrame, text_col: str = "text", label_col: str = "label"
) -> DatasetDict:
    def to_ds(df: pd.DataFrame) -> Dataset:
        df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
        df["label"] = df["label"].map(label2id)
        return Dataset.from_pandas(df, preserve_index=False)

    return DatasetDict(train=to_ds(tr), validation=to_ds(va))


def preprocess(tokenizer, max_length: int = 192):
    def _fn(batch):
        enc = tokenizer(
            batch["text"], truncation=True, padding="max_length", max_length=max_length
        )
        enc["labels"] = batch["label"]
        return enc

    return _fn


class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights=None, **kwargs):
        # Prefer processing_class over tokenizer to avoid warnings
        if "tokenizer" in kwargs and "processing_class" not in kwargs:
            kwargs["processing_class"] = kwargs["tokenizer"]
        super().__init__(*args, **kwargs)
        self.class_weights = None
        if class_weights is not None:
            self.class_weights = torch.as_tensor(class_weights, dtype=torch.float)

    def compute_loss(
        self,
        model,
        inputs: Dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Optional[int] = None,
    ):
        labels = inputs.get("labels")
        outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
        logits = outputs.logits if hasattr(outputs, "logits") else outputs.get("logits")

        if self.class_weights is not None:
            loss_fct = torch.nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        else:
            loss_fct = torch.nn.CrossEntropyLoss()

        loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Single CSV with text + label columns (and optional split)")
    ap.add_argument("--text_col", default="text")
    ap.add_argument("--label_col", default="label")
    ap.add_argument("--split_col", default=None, help="If provided, use this column to split train/val")
    ap.add_argument("--val_ratio", type=float, default=0.2, help="If no split_col, use this ratio for stratified split")
    ap.add_argument(
        "--base_model",
        default=os.getenv("CLINICALBERT_BASE", "emilyalsentzer/Bio_ClinicalBERT"),
    )
    ap.add_argument("--out_dir", default="ckpt_clinicalbert_triage_5")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup_ratio", type=float, default=0.06)
    ap.add_argument("--max_length", type=int, default=192)
    args = ap.parse_args()

    # 1) Load the single CSV and build train/val splits
    tr, va = load_single_csv(
        args.csv, text_col=args.text_col, label_col=args.label_col, split_col=args.split_col, val_ratio=args.val_ratio
    )

    # 2) Tokenizer & model
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=len(LABELS), id2label=id2label, label2id=label2id
    )

    # 3) HF Datasets + preprocessing
    ds = make_hf_dataset(tr, va, args.text_col, args.label_col)
    ds = ds.map(preprocess(tokenizer, args.max_length), batched=True, remove_columns=["text", "label"])

    # 4) Metrics
    metric_acc = evaluate.load("accuracy")
    metric_f1 = evaluate.load("f1")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = logits.argmax(-1)
        return {
            "accuracy": metric_acc.compute(predictions=preds, references=labels)["accuracy"],
            "f1_macro": metric_f1.compute(predictions=preds, references=labels, average="macro")["f1"],
        }

    # 5) Class weights from *train* distribution (inverse frequency)
    counts = Counter(tr[args.label_col])
    total = sum(counts.values())
    freqs = [counts.get(lbl, 0) / total for lbl in LABELS]
    inv = [1.0 / max(f, 1e-6) for f in freqs]
    w = torch.tensor(inv, dtype=torch.float)

    # 6) Training args
    training_args = TrainingArguments(
        output_dir=args.out_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        report_to=[],
        fp16=torch.cuda.is_available(),
        logging_steps=50,
    )

    # 7) Trainer
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        class_weights=w,
    )

    # 8) Train & save
    trainer.train()
    trainer.save_model(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    print("Saved fine-tuned model to", args.out_dir)


if __name__ == "__main__":
    main()