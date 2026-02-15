#!/usr/bin/env python3
# (truncated header in chat for brevity; full docstring kept minimal to avoid buffer issues)
import argparse, csv
from typing import List, Optional
import pandas as pd

LABELS = ["Green","Yellow","Orange","Red"]
TEXT_HINTS = ["chief","complain","complaint","symptom","diagnosis","note","history","present","assessment","impression"]
VITAL_COLS = [("SBP","SBP"),("DBP","DBP"),("HR","HR"),("RR","RR"),("BT","Temp"),("Temperature","Temp"),("Saturation","SpO2"),("SpO2","SpO2"),("O2","SpO2")]

def map_label(x):
    if pd.isna(x): return None
    s = str(x).strip().lower()
    if s in ["red","critical","level 1","l1","1"]: return "Red"
    if s in ["orange","emergent","level 2","l2","2"]: return "Orange"
    if s in ["yellow","urgent","level 3","l3","3"]: return "Yellow"
    if s in ["green","non-urgent","non urgent","level 4","level 5","l4","l5","4","5"]: return "Green"
    try:
        i = int(s)
        if 0 <= i <= 3: return LABELS[i]
        if 1 <= i <= 4: return {1:"Red",2:"Orange",3:"Yellow",4:"Green"}[i]
        if 1 <= i <= 5:
            return "Red" if i==1 else "Orange" if i==2 else "Yellow" if i==3 else "Green"
    except Exception:
        pass
    cap = s.capitalize()
    return cap if cap in LABELS else None

def try_read_csv(path: str, sep: Optional[str], encoding: Optional[str]) -> pd.DataFrame:
    if sep is not None or encoding is not None:
        return pd.read_csv(path, sep=sep if sep is not None else ",", encoding=encoding or "utf-8", engine="python")
    try:
        return pd.read_csv(path)
    except Exception:
        pass
    for s in [",",";","\t","|"]:
        try:
            return pd.read_csv(path, sep=s, encoding="utf-8", engine="python")
        except Exception:
            continue
    for s in [",",";","\t","|"]:
        try:
            return pd.read_csv(path, sep=s, encoding="latin1", engine="python")
        except Exception:
            continue
    # Final sniff attempt
    try:
        with open(path, "rb") as f:
            head = f.read(50000)
        for enc in ["utf-8","utf-8-sig","latin1"]:
            try:
                text = head.decode(enc, errors="strict")
                dialect = csv.Sniffer().sniff(text, delimiters=[",",";","\t","|"])
                return pd.read_csv(path, sep=dialect.delimiter, encoding=enc, engine="python")
            except Exception:
                continue
    except Exception:
        pass
    raise RuntimeError("Failed to read CSV. Try passing --sep and/or --encoding explicitly.")

def pick_text_columns(df: pd.DataFrame, label_col: str) -> List[str]:
    cols = []
    for c in df.columns:
        lc = str(c).lower()
        if any(k in lc for k in TEXT_HINTS):
            cols.append(c)
    if not cols:
        for c in df.columns:
            if c == label_col: 
                continue
            if not pd.api.types.is_numeric_dtype(df[c]):
                cols.append(c)
    if not cols:
        cols = [label_col]
    return cols

def build_text(df: pd.DataFrame, text_cols: List[str]) -> pd.Series:
    parts = [df[c].astype(str) for c in text_cols]
    for vcol, vname in VITAL_COLS:
        if vcol in df.columns:
            parts.append((vname + ":" + df[vcol].astype(str)))
    out = parts[0]
    for p in parts[1:]:
        out = out + " | " + p
    return out.fillna("").astype(str)

def resolve_label_col(df: pd.DataFrame, pref: Optional[str]) -> str:
    if pref and pref in df.columns:
        return pref
    candidates = [c for c in df.columns if str(c).lower() in ["triagelevel","label","triage","category","class"]]
    if candidates:
        return candidates[0]
    few_unique = [(c, df[c].nunique(dropna=True)) for c in df.columns]
    few_unique = [c for c,u in few_unique if u<=6]
    if few_unique:
        return few_unique[0]
    raise ValueError("Could not infer label column. Please pass --label_col.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val_out", default=None)
    ap.add_argument("--val_ratio", type=float, default=0.2)
    ap.add_argument("--label_col", default=None)
    ap.add_argument("--sep", default=None)
    ap.add_argument("--encoding", default=None)
    ap.add_argument("--text_cols", nargs="*", default=None)
    args = ap.parse_args()

    df = try_read_csv(args.inp, args.sep, args.encoding)

    label_col = resolve_label_col(df, args.label_col)
    labels = df[label_col].apply(map_label)
    keep = labels.notna()
    if keep.sum() == 0:
        raise RuntimeError(f"No mappable labels found in column '{label_col}'. Try --label_col or check values.")

    df = df[keep].copy()
    df["label"] = labels[keep]

    if args.text_cols:
        missing = [c for c in args.text_cols if c not in df.columns]
        if missing:
            raise RuntimeError(f"Requested text columns not found: {missing}")
        text_cols = args.text_cols
    else:
        text_cols = pick_text_columns(df, label_col)

    df["text"] = build_text(df, text_cols)

    out_df = df[["text","label"]].reset_index(drop=True)

    if args.val_out:
        try:
            from sklearn.model_selection import StratifiedShuffleSplit
            splitter = StratifiedShuffleSplit(n_splits=1, test_size=max(0.01, min(0.9, args.val_ratio)), random_state=42)
            y = out_df["label"]
            idx_train, idx_val = next(splitter.split(out_df, y))
            train_df = out_df.iloc[idx_train].reset_index(drop=True)
            val_df = out_df.iloc[idx_val].reset_index(drop=True)
        except Exception:
            shuffled = out_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
            n_val = max(1, int(len(shuffled) * args.val_ratio))
            val_df = shuffled.iloc[:n_val].reset_index(drop=True)
            train_df = shuffled.iloc[n_val:].reset_index(drop=True)

        train_df.to_csv(args.out, index=False)
        val_df.to_csv(args.val_out, index=False)
        print(f"Wrote TRAIN: {args.out} rows={len(train_df)}  VAL: {args.val_out} rows={len(val_df)}")
    else:
        out_df.to_csv(args.out, index=False)
        print(f"Wrote {args.out} rows={len(out_df)}")

if __name__ == "__main__":
    main()
