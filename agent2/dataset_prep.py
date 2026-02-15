
"""
Prepare a Kaggle dataset into a CSV for ClinicalBERT fine-tuning.

This script expects inputs like the Kaggle ER triage or similar:
- Columns may include: 'Chief_complain', 'Diagnosis in ED', 'NRS_pain', 'SBP','DBP','HR','RR','BT','Saturation','KTAS duration_min', 'TriageLevel' ...
We will concatenate relevant text-like fields into a 'text' column, and map triage to ["Green","Yellow","Orange","Red"].

Usage:
    python dataset_prepare.py --in data.csv --out train.csv --label_col TriageLevel
"""
import argparse, pandas as pd, numpy as np

def map_label(x):
    # Map numeric or string triage to 4 buckets. Adjust per dataset.
    s = str(x).strip().lower()
    # KTAS levels 1..5 -> map (1 Red, 2 Orange, 3 Yellow, 4/5 Green)
    if s in ["1","level 1","critical","red"]:
        return "Red"
    if s in ["2","level 2","orange","emergent"]:
        return "Orange"
    if s in ["3","level 3","yellow","urgent"]:
        return "Yellow"
    if s in ["4","5","level 4","level 5","green","non-urgent"]:
        return "Green"
    # fallback
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label_col", default="TriageLevel")
    args = ap.parse_args()

    df = pd.read_csv(args.inp, sep = ';', encoding="latin1")
    # Choose available text-ish columns (adjust as needed)
    cols = [c for c in df.columns if any(k in c.lower() for k in ["chief","diagnosis","symptom","complain","note","history"])]
    if not cols:
        cols = [args.label_col]  # fallback

    # Build text: join selected text fields + vitals snippets if present
    parts = []
    for c in cols:
        parts.append(df[c].astype(str))
    # add lightweight vitals text if present
    for vcol, vname in [("SBP","SBP"),("DBP","DBP"),("HR","HR"),("RR","RR"),("BT","Temp"),("Saturation","SpO2")]:
        if vcol in df.columns:
            parts.append(vname + ":" + df[vcol].astype(str))

    text = parts[0]
    for p in parts[1:]:
        text = text + " | " + p

    out = pd.DataFrame({
        "text": text.fillna("").astype(str),
        "label": df[args.label_col].apply(map_label)
    })
    out = out[out["label"].notna()].reset_index(drop=True)
    out.to_csv(args.out, index=False)
    print("Wrote", args.out, "rows:", len(out))

if __name__ == "__main__":
    main()
