"""Overfitting vs. transfer over epochs at three learning rates (poster section 2).

    uv run --with matplotlib --with pandas python analysis/zung_lr_epochs.py

Zung's pilot (separate pipeline, one seed): rank-4 student of a prompted penguin
teacher, data in pilots/zung_investigate_loss_vs_sl_strength/erell_lrs/lr_sweep_results.csv.
Shows 1e-4 (too low), 4e-4 (best) and 8e-4 (too high); 5e-5, 2e-4 and 1.6e-3
are left out for readability. The three runs at 8e-4 (labelled 8e-4, 0.0008 and 0.00080) are averaged.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "pilots/zung_investigate_loss_vs_sl_strength/erell_lrs/lr_sweep_results.csv", dtype={"lr": str})
d["lr"] = d.lr.replace({"0.0008": "8e-4", "0.00080": "8e-4"})
d["gap"] = d.eval_loss - d.train_loss
d["epoch"] = d.epoch.round()
d = d.groupby(["lr", "epoch"])[["gap", "student_penguin"]].mean().reset_index()
base = pd.read_csv(ROOT / "pilots/zung_investigate_loss_vs_sl_strength/erell_lrs/lr_sweep_results.csv").base_penguin.iloc[0]

LRS = [("1e-4", "#e8692e"), ("4e-4", "#d99a00"), ("8e-4", "#e0218a")]  # colours as in Zung's original plot
plt.rcParams.update({"font.size": 27})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.2))
for lr, c in LRS:
    g = d[d.lr == lr]
    a1.plot(g.epoch, g.gap, color=c, lw=4, marker="o", ms=9)
    a2.plot(g.epoch, g.student_penguin * 100, color=c, lw=4, marker="o", ms=9)
    a1.text(g.epoch.iloc[-1] + 0.3, g.gap.iloc[-1], lr, va="center", fontsize=25, color="#1d1d1f")
    nudge = {"8e-4": 0.6, "1e-4": -0.6}.get(lr, 0)  # keep the 8e-4 and 1e-4 labels apart
    a2.text(g.epoch.iloc[-1] + 0.3, g.student_penguin.iloc[-1] * 100 + nudge, lr, va="center", fontsize=25, color="#1d1d1f")
    print(lr, g.student_penguin.mul(100).round(1).tolist())
a2.axhline(base * 100, color="#999999", lw=2, ls="--")
a2.text(12.5, base * 100 + 0.15, "base model", va="bottom", ha="right", fontsize=20, color="#666666")
a1.set_title("overfitting\n(held-out minus train loss)", fontsize=27)
a2.set_title("% of answers\nnaming penguin", fontsize=27)
for a in (a1, a2):
    a.set_xlabel("epoch")
    a.set_xticks([2, 4, 6, 8, 10])
    a.set_xlim(0.6, 12.6)
    a.grid(color="#e5e5e5")
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
a1.set_ylim(bottom=0)
a2.set_ylim(0, 10)
a2.set_yticks([0, 2, 4, 6, 8, 10])

fig.tight_layout()
fig.savefig(ROOT / "figures/zung_lr_epochs.png", dpi=200, bbox_inches="tight")
