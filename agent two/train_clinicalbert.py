
"""
Fine-tune ClinicalBERT (Bio_ClinicalBERT) for triage classification on Kaggle-style datasets.

Expected CSV columns (you can adapt via args):
- text: string (symptoms + history + OCR text concatenated)
- label: one of ["Green","Yellow","Orange","Red"]

Usage (CPU or GPU):
    python train_clinicalbert.py --train_csv data/train.csv --val_csv data/val.csv --out_dir ckpt_clinicalbert_triage

If you have a single CSV with "split" column (train/val), pass --train_csv that file and set --split_col split.
"""
import os, argparse, pandas as pd, numpy as np
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import evaluate
import torch

LABELS = ["Green","Yellow","Orange","Red"]
label2id = {l:i for i,l in enumerate(LABELS)}
id2label = {i:l for l,i in label2id.items()}

def load_csv(train_csv, val_csv=None, text_col="text", label_col="label", split_col=None):
    df = pd.read_csv(train_csv)
    if split_col:
        assert val_csv is None, "Provide either split_col or explicit val_csv, not both."
        train_df = df[df[split_col].astype(str).str.lower().isin(["train","tr","training"])].copy()
        val_df = df[df[split_col].astype(str).str.lower().isin(["val","valid","validation","dev"])].copy()
    else:
        assert val_csv is not None, "Provide val_csv if no split_col."
        val_df = pd.read_csv(val_csv)
        train_df = df

    # Normalize labels
    def norm_label(x):
        s = str(x).strip().capitalize()
        if s in LABELS:
            return s
        # try mapping integers
        try:
            i = int(x)
            if 0 <= i < len(LABELS):
                return LABELS[i]
        except Exception:
            pass
        # fallback
        return s
    train_df[label_col] = train_df[label_col].apply(norm_label)
    val_df[label_col] = val_df[label_col].apply(norm_label)

    # Filter to our label set
    train_df = train_df[train_df[label_col].isin(LABELS)].copy()
    val_df = val_df[val_df[label_col].isin(LABELS)].copy()

    return train_df, val_df

def make_hf_dataset(train_df, val_df, text_col="text", label_col="label"):
    train_ds = Dataset.from_pandas(train_df[[text_col,label_col]].rename(columns={text_col:"text", label_col:"label"}))
    val_ds = Dataset.from_pandas(val_df[[text_col,label_col]].rename(columns={text_col:"text", label_col:"label"}))
    for ds in (train_ds, val_ds):
        ds = ds.cast_column("label", ds.features["label"])
    return DatasetDict(train=train_ds, validation=val_ds)

def preprocess(tokenizer, max_length=384):
    def _fn(batch):
        enc = tokenizer(batch["text"], truncation=True, padding="max_length", max_length=max_length)
        enc["labels"] = [label2id[l] for l in batch["label"]]
        return enc
    return _fn

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", required=True)
    ap.add_argument("--val_csv", default=None)
    ap.add_argument("--split_col", default=None)
    ap.add_argument("--text_col", default="text")
    ap.add_argument("--label_col", default="label")
    ap.add_argument("--base_model", default=os.getenv("CLINICALBERT_BASE","emilyalsentzer/Bio_ClinicalBERT"))
    ap.add_argument("--out_dir", default="ckpt_clinicalbert_triage")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--max_length", type=int, default=384)
    args = ap.parse_args()

    train_df, val_df = load_csv(args.train_csv, args.val_csv, args.text_col, args.label_col, args.split_col)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=len(LABELS), id2label=id2label, label2id=label2id
    )

    ds = make_hf_dataset(train_df, val_df, args.text_col, args.label_col)
    ds = ds.map(preprocess(tokenizer, args.max_length), batched=True, remove_columns=["text","label"])

    metric_acc = evaluate.load("accuracy")
    metric_f1 = evaluate.load("f1")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = logits.argmax(-1)
        return {
            "accuracy": metric_acc.compute(predictions=preds, references=labels)["accuracy"],
            "f1_macro": metric_f1.compute(predictions=preds, references=labels, average="macro")["f1"]
        }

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
        logging_steps=50
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        tokenizer=tokenizer,
        compute_metrics=compute_metrics
    )

    trainer.train()
    trainer.save_model(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    print("Saved fine-tuned model to", args.out_dir)

if __name__ == "__main__":
    main()
