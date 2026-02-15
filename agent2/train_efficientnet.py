
"""
Fine-tune EfficientNet-B0 for accident triage classification.

Dataset layout options:
1) Folders:
   data/
     train/
       Red/
       Orange/
       Yellow/
       Green/
     val/
       Red/...
2) CSV with paths:
   image_path,label   where label in ["Green","Yellow","Orange","Red"]

Usage:
  python train_efficientnet.py --data_dir data --out_dir ckpt_accident_cnn
Or:
  python train_efficientnet.py --train_csv train.csv --val_csv val.csv --root_img_dir data --out_dir ckpt_accident_cnn
"""
import os, argparse, time
from typing import Optional
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from PIL import Image
import pandas as pd
import numpy as np

TRIAGE_LABELS = ["Green","Yellow","Orange","Red"]
LABEL2IDX = {l:i for i,l in enumerate(TRIAGE_LABELS)}

class CSVDataset(Dataset):
    def __init__(self, csv_path: str, root_dir: Optional[str]=None, tf=None):
        self.df = pd.read_csv(csv_path)
        self.root = root_dir or ""
        self.tf = tf
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        path = row["image_path"]
        label = str(row["label"]).strip().capitalize()
        if label not in TRIAGE_LABELS:
            # try int mapping
            try:
                label = TRIAGE_LABELS[int(label)]
            except Exception:
                label = TRIAGE_LABELS[0]
        p = path if os.path.isabs(path) else os.path.join(self.root, path)
        img = Image.open(p).convert("RGB")
        if self.tf: img = self.tf(img)
        return img, LABEL2IDX[label]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=None, help="Folder with train/val subfolders")
    ap.add_argument("--train_csv", default=None)
    ap.add_argument("--val_csv", default=None)
    ap.add_argument("--root_img_dir", default=None)
    ap.add_argument("--out_dir", default="ckpt_accident_cnn")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--freeze_backbone", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tf_train = transforms.Compose([
        transforms.Resize((256,256)),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    tf_val = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

    if args.data_dir:
        train_ds = datasets.ImageFolder(os.path.join(args.data_dir,"train"), transform=tf_train)
        val_ds = datasets.ImageFolder(os.path.join(args.data_dir,"val"), transform=tf_val)
    else:
        assert args.train_csv and args.val_csv, "Provide either --data_dir or (--train_csv & --val_csv)."
        train_ds = CSVDataset(args.train_csv, root_dir=args.root_img_dir, tf=tf_train)
        val_ds = CSVDataset(args.val_csv, root_dir=args.root_img_dir, tf=tf_val)

    train_loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.bs, shuffle=False, num_workers=2, pin_memory=True)

    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, len(TRIAGE_LABELS))
    model = model.to(device)

    if args.freeze_backbone:
        for name, p in model.features.named_parameters():
            p.requires_grad = False

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    crit = nn.CrossEntropyLoss()

    best_f1 = 0.0
    os.makedirs(args.out_dir, exist_ok=True)

    def evaluate():
        model.eval()
        correct = 0; total = 0
        from sklearn.metrics import f1_score
        ys=[]; ps=[]
        with torch.no_grad():
            for x,y in val_loader:
                x,y = x.to(device), y.to(device)
                logits = model(x)
                pred = torch.argmax(logits, dim=-1)
                correct += (pred==y).sum().item()
                total += y.numel()
                ys += y.detach().cpu().tolist()
                ps += pred.detach().cpu().tolist()
        acc = correct/total if total>0 else 0
        f1 = f1_score(ys, ps, average="macro")
        return acc, f1

    for epoch in range(1, args.epochs+1):
        model.train()
        for x,y in train_loader:
            x,y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
        acc, f1 = evaluate()
        print(f"Epoch {epoch}: val_acc={acc:.4f} val_f1={f1:.4f}")
        # save if best
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), os.path.join(args.out_dir, "best.pt"))
    print("Saved best model to", os.path.join(args.out_dir,"best.pt"))

if __name__ == "__main__":
    main()
