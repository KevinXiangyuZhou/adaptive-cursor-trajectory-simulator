"""Budget size D0 implied by each participant's gaze (R1: budget set from gaze).

On a uniform corridor the difficulty budget gives the lookahead
h = D0 * W^gamma * W_ref^(1 - gamma). For every fixation that lands ahead of
the cursor (the fixation-onset lead of Sec. 5.1) the implied budget is
lead / (W^gamma * W_ref^(1 - gamma)); a participant's D0 is the median over
their fixations in the TRAINING widths (10 and 50 mm), so the held-out widths
stay held out. Writes {letter: {"budget.D0": value}} for submit_derived.sh
--per-participant.

  python paper/gaze_calibrated_budget.py [--quant-dir paper/quant] [--out eval/eval-anchor-drive/gaze_budget_10p.json]
"""
import argparse
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
GAMMA, W_REF = 0.66, 0.026
TRAIN_WIDTHS_MM = (10.0, 50.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant-dir", default=str(HERE / "quant"))
    ap.add_argument("--out", default=str(HERE.parent / "eval" / "eval-anchor-drive" / "gaze_budget_10p.json"))
    a = ap.parse_args()
    h = pd.read_csv(Path(a.quant_dir) / "cycles_human.csv")
    ahead = h[h["lead_post"] > 0].copy()
    ahead["d0"] = ahead["lead_post"] / ((ahead["width_mm"] / 1000.0) ** GAMMA * W_REF ** (1 - GAMMA))
    train = ahead[ahead["width_mm"].isin(TRAIN_WIDTHS_MM)]
    out = {}
    for L, g in train.groupby("participant"):
        out[L] = {"budget.D0": round(float(g["d0"].median()), 4)}
        by_w = ahead[ahead["participant"] == L].groupby("width_mm")["d0"].median().round(2).to_dict()
        print(f"{L}: D0 = {out[L]['budget.D0']:.2f} from {len(g)} fixations at {TRAIN_WIDTHS_MM} mm; "
              f"by width {by_w}")
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
