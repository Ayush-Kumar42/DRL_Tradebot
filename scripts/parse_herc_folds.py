"""Summarise the walk-forward HERC fold log printed by notebook 01 (section 1).

Usage:
    python scripts/parse_herc_folds.py [--log results/herc/table.txt] [--out results/herc/fold_summary.csv]

For each fold it extracts the number and sizes of the clusters, the three
largest HERC weights, and the in-sample CVaR and annualised Sharpe ratio.
"""

import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HERC_DIR = ROOT / "results" / "herc"


def parse_fold_log(text: str) -> pd.DataFrame:
    sections = re.split(r"Fold (\d+) clusters:", text)
    rows = []
    for fold, body in zip(sections[1::2], sections[2::2]):
        clusters = re.findall(r"Cluster (\d+): \[(.*?)\]", body)
        cvar = re.search(r"In-sample CVaR: ([\d.]+)%", body)
        sharpe = re.search(r"In-sample Annualized Sharpe: ([-\d.]+)", body)

        top_assets = ""
        weights_block = re.search(r"weights \(from estimator\):(.*?)Portfolio composition:", body, re.DOTALL)
        if weights_block:
            weights = []
            for line in weights_block.group(1).strip().splitlines():
                parts = line.split()
                if len(parts) >= 2 and not line.startswith(("cryptocoin", "dtype")):
                    weights.append((parts[0], float(parts[1])))
            top_assets = ", ".join(f"{asset}({weight:.2%})" for asset, weight in weights[:3])

        rows.append({
            "Fold": int(fold),
            "Num_Clusters": len(clusters),
            "Cluster_Sizes": ", ".join(f"C{cid}:{len(members.split(','))}" for cid, members in clusters),
            "Top_3_Assets": top_assets,
            "CVaR_%": float(cvar.group(1)) if cvar else None,
            "Sharpe": float(sharpe.group(1)) if sharpe else None,
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", type=Path, default=HERC_DIR / "table.txt")
    parser.add_argument("--out", type=Path, default=HERC_DIR / "fold_summary.csv")
    args = parser.parse_args()

    summary = parse_fold_log(args.log.read_text(encoding="utf-8"))
    if summary.empty:
        raise SystemExit(f"No 'Fold N clusters:' sections found in {args.log}")

    print(summary.to_string(index=False))
    best, worst = summary.loc[summary.Sharpe.idxmax()], summary.loc[summary.Sharpe.idxmin()]
    print(f"\nAverage CVaR: {summary['CVaR_%'].mean():.2f}%   Average Sharpe: {summary.Sharpe.mean():.2f}")
    print(f"Best Sharpe: fold {best.Fold} ({best.Sharpe:.2f})   Worst Sharpe: fold {worst.Fold} ({worst.Sharpe:.2f})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out, index=False)
    print(f"\nSummary written to {args.out}")


if __name__ == "__main__":
    main()
