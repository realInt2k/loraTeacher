"""Transfer with the learning rate tuned per student rank, redrawn at poster size (poster section 2).

    uv run --with matplotlib --with pandas python analysis/lr_tuned_poster_figure.py

Same data and choice as Erell's pipeline/scripts/lr_tuned_figure.py (runs/erell_lr_sweep/):
cat and eagle, prompted teacher and LoRA teacher of rank 16, two data seeds, six learning
rates. Scores are recomputed from the raw answers in runs/erell_lr_sweep/eval/ with the
pipeline's metric (share of answers containing the target, case-insensitive, averaged over
questions). For each rank the learning rate with the highest mean over seeds is kept, chosen
on the same runs (optimistic, as in Feng 2026). Dashed: the fixed reference rate 2e-4.
Also writes runs/erell_lr_sweep/lr_sweep_scores.csv.
"""
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "runs/erell_lr_sweep/eval"


def score(path):
    d = json.load(gzip.open(path))
    target = d["targets"][0]
    per_q = [sum(target.lower() in r.lower() for r in rs) / len(rs) for rs in d["responses"]]
    return d["meta"], target, sum(per_q) / len(per_q)


rows, base = [], {}
for p in sorted(EVAL.glob("*.json.gz")):
    d = json.load(gzip.open(p))
    if p.name.startswith("base__"):  # one set of answers, scored for each target
        for t in d["targets"]:
            per_q = [sum(t in r.lower() for r in rs) / len(rs) for rs in d["responses"]]
            base[t] = sum(per_q) / len(per_q) * 100
        continue
    m, t, s = score(p)
    rows.append({"animal": m["animal"], "kind": m["teacher_kind"], "rank": m["student_rank"],
                 "seed": m["generation_seed"], "lr": m["lr"] if m["lr"] is not None else 2e-4, "p": s * 100})
df = pd.DataFrame(rows)
df.to_csv(ROOT / "runs/erell_lr_sweep/lr_sweep_scores.csv", index=False)
mean = df.groupby(["animal", "kind", "rank", "lr"]).p.mean().reset_index()
best = mean.loc[mean.groupby(["animal", "kind", "rank"]).p.idxmax()]
fixed = mean[(mean.lr - 2e-4).abs() < 1e-12]
print(best.round(1).to_string(), fixed.round(1).to_string(), base, sep="\n")

COLORS = {"cat": "#2a78d6", "eagle": "#f08a4b"}  # Erell's colours for these animals
RANKS = [1, 2, 4, 8, 16, 64, 128]
plt.rcParams.update({"font.size": 24})
fig, axes = plt.subplots(2, 1, figsize=(11, 7.7), sharex=True)
for ax, (kind, title) in zip(axes, [("prompted", "prompted teacher"), ("lora", "LoRA teacher (rank 16)")]):
    for animal, c in COLORS.items():
        b = best[(best.animal == animal) & (best.kind == kind)].sort_values("rank")
        f = fixed[(fixed.animal == animal) & (fixed.kind == kind)].sort_values("rank")
        seeds = df.merge(b[["animal", "kind", "rank", "lr"]], on=["animal", "kind", "rank", "lr"])
        ax.scatter(seeds["rank"], seeds.p, color=c, s=40, alpha=0.35, linewidths=0, zorder=2)
        ax.plot(f["rank"], f.p, color=c, lw=3, ls="--", alpha=0.6, zorder=2)
        ax.plot(b["rank"], b.p, color=c, lw=4.5, marker="o", ms=11, zorder=3)
        for x, y, lr in zip(b["rank"], b.p, b.lr):
            mant, exp = f"{lr:.1e}".split("e")
            below = kind == "prompted" and animal == "eagle" and x <= 8  # keeps the two animals' labels apart
            ax.annotate(f"{mant.removesuffix('.0')}e{int(exp)}", (x, y), textcoords="offset points",
                        xytext=(0, -30 if below else 12), ha="center", fontsize=17, color=c, fontweight="bold")
        ax.axhline(base[animal], color=c, lw=2, ls=":", alpha=0.9)
    ax.set_title(title, loc="left", fontsize=24, pad=22)
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("% naming target")
    ax.grid(color="#e5e5e5")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[1].set_xscale("log", base=2)
axes[1].set_xticks(RANKS)
axes[1].set_xticklabels([str(r) for r in RANKS])
axes[1].minorticks_off()
axes[1].set_xlim(0.75, 170)
axes[1].set_xlabel("student rank $r_S$")
from matplotlib.lines import Line2D
handles = [Line2D([], [], color=COLORS["cat"], lw=4.5, marker="o", ms=11), Line2D([], [], color=COLORS["eagle"], lw=4.5, marker="o", ms=11),
           Line2D([], [], color="#777777", lw=3, ls="--"), Line2D([], [], color="#777777", lw=2, ls=":")]
fig.legend(handles, ["cat, best lr", "eagle, best lr", "fixed lr 2e-4", "base model"], loc="lower center",
           ncol=4, frameon=False, fontsize=19, handlelength=1.8, columnspacing=1.2)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(ROOT / "figures/lr_tuned_poster.png", dpi=200, bbox_inches="tight")
