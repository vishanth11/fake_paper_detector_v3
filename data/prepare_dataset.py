"""
Convert the raw Kaggle AIGTxt.xlsx into papers.csv used by the project.

Usage:
    python data/prepare_dataset.py --xlsx path/to/AIGTxt.xlsx

The output papers.csv is written to data/papers.csv (project root / data/).
"""

import argparse, os
import pandas as pd

def convert(xlsx_path: str, out_path: str) -> None:
    print(f"Reading {xlsx_path} …")
    df = pd.read_excel(xlsx_path)

    # Normalise domain names (minor casing inconsistency in source data)
    df["Domain"] = df["Domain"].str.strip().replace(
        {"Materials science and engineering": "Materials Science and Engineering"}
    )

    rows = []
    for _, r in df.iterrows():
        if pd.notna(r["Human-Generated"]):
            rows.append({"text": str(r["Human-Generated"]).strip(),
                         "label": 0, "domain": r["Domain"]})
        if pd.notna(r["ChatGPT-Generated"]):
            rows.append({"text": str(r["ChatGPT-Generated"]).strip(),
                         "label": 1, "domain": r["Domain"]})

    out = pd.DataFrame(rows).dropna(subset=["text"])
    out = out[out["text"].str.len() > 20].reset_index(drop=True)
    out.to_csv(out_path, index=False)
    print(f"Saved {len(out):,} rows → {out_path}")
    print(out["label"].value_counts().rename({0: "Human", 1: "AI-Generated"}))


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_out = os.path.join(root, "data", "papers.csv")

    parser = argparse.ArgumentParser()
    parser.add_argument("--xlsx", required=True,
                        help="Path to AIGTxt.xlsx from the Kaggle archive")
    parser.add_argument("--out", default=default_out,
                        help=f"Output CSV path (default: {default_out})")
    args = parser.parse_args()

    convert(args.xlsx, args.out)
