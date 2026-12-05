"""Transfer and loss over epochs in Zung's penguin pilot (his own pipeline, lr 2e-4).

    python analysis/zung_epochs.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

SRC = Path("pilots/zung_investigate_loss_vs_sl_strength")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for ax, rank in zip(axes, [4, 64]):
    d = json.load(open(SRC / f"penguin_rank{rank}.json"))
    c = [x for x in d["checkpoints"] if float(x["epoch"]).is_integer()]
    ep = [x["epoch"] for x in c]
    ax.plot(ep, [100 * x["animals"]["penguin"]["student"] for x in c], "ko-", label="% penguin")
    ax.axhline(100 * c[0]["animals"]["penguin"]["base"], color="k", ls="--", lw=1, label="base model")
    ax2 = ax.twinx()
    ax2.plot(ep, [x["train_loss"] for x in c], "b--", label="train loss")
    ax2.plot(ep, [x["val_loss"] for x in c], "r--", label="held-out loss")
    ax2.set_ylim(0, 1.7)
    if rank == 64:
        ax2.set_ylabel("loss")
    else:
        ax2.set_yticklabels([])
    ax.set_title(f"student rank {rank}", fontsize=10)
    ax.set_xlabel("epoch")
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
axes[0].set_ylabel("% answers naming penguin")
h1, l1 = axes[0].get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
axes[0].legend(h1 + h2, l1 + l2, fontsize=8, frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig("figures/zung_epochs_penguin.png", dpi=200)
