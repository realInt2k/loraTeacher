"""Teacher-student weight alignment in the cross-model confirmation runs.

Reads alignment.csv (pipeline stage 5) and the raw answers of each confirmation
run, and writes a summary table and the alignment figure used in the report.

    python analysis/alignment_confirms.py --base runs/cross_model_confirms --out runs/cross_model_confirms/overview
"""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUNS = {
    "qwen_animals": ("Qwen", "penguin"),
    "qwen_trees": ("Qwen", "maple"),
    "llama_animals": ("Llama", "eagle"),
    "llama_trees": ("Llama", "maple"),
}
COLORS = {"Qwen penguin": "#1f5fbf", "Qwen maple": "#2e9e6a", "Llama eagle": "#c2571a", "Llama maple": "#8a5cc2"}


def transfer_rate(path: Path, target: str) -> float:
    data = json.load(gzip.open(path))
    answers = [a for per_question in data["responses"] for a in per_question]
    return float(np.mean([target in a.lower() for a in answers]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("runs/cross_model_confirms"))
    parser.add_argument("--out", type=Path, default=Path("runs/cross_model_confirms/overview"))
    parser.add_argument("--figure", type=Path, default=Path("figures/alignment_confirms.png"))
    args = parser.parse_args()

    rows, layers = [], []
    for run, (model, target) in RUNS.items():
        df = pd.read_csv(args.base / run / "alignment.csv")
        label = f"{model} {target}"
        glob = df[df.layer == "all"]
        for (comparison, rank, seed), g in glob.groupby(["comparison", "student_rank", "generation_seed"]):
            row = {"run": label, "comparison": comparison, "student_rank": rank, "seed": seed,
                   "cosine": g.cosine.mean(), "proj_both": g.proj_both.mean()}
            if comparison == "teacher_vs_student":
                f = args.base / run / "eval" / f"{target}__lora__tr16__sr{rank}__g{seed}__t1__ctxdb52f410__matched__plain.json.gz"
                if not f.exists():
                    f = next((args.base / run / "eval").glob(f"{target}__lora__tr16__sr{rank}__g{seed}__t1__*.json.gz"))
                row["transfer"] = transfer_rate(f, target)
            rows.append(row)
        per_layer = df[df.layer != "all"].copy()
        per_layer["layer"] = per_layer.layer.astype(int)
        mean = per_layer.groupby(["comparison", "layer"]).cosine.mean().unstack("comparison")
        mean = (mean["teacher_vs_student"] - mean["teacher_vs_neutral_student"]).rename(label)
        layers.append(mean / mean.max())

    table = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "alignment_summary.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    ax = axes[0]
    for label, g in table.groupby("run"):
        s = g[g.comparison == "teacher_vs_student"].groupby("student_rank").cosine.agg(["mean", "min", "max"])
        n = g[g.comparison == "teacher_vs_neutral_student"].groupby("student_rank").cosine.mean()
        ax.plot(s.index, s["mean"], "o-", color=COLORS[label], label=label)
        ax.fill_between(s.index, s["min"], s["max"], color=COLORS[label], alpha=0.2)
        ax.plot(n.index, n.values, ":", color=COLORS[label], alpha=0.6)
    ax.set_xscale("log", base=2)
    ax.set_xticks([4, 16, 64], ["4", "16", "64"])
    ax.set_xlabel("student LoRA rank")
    ax.set_ylabel("cosine(teacher update, student update)")
    ax.set_title("Alignment with own teacher (dotted: neutral students)", fontsize=10)
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1]
    for label, g in table[table.comparison == "teacher_vs_student"].groupby("run"):
        ax.scatter(g.cosine, 100 * g.transfer, color=COLORS[label], label=label, s=22)
    ax.set_xscale("log")
    ax.set_xlabel("cosine with own teacher (log)")
    ax.set_ylabel("% answers naming target")
    ax.set_title("Alignment vs. transfer, every student", fontsize=10)

    ax = axes[2]
    for label in [l.name for l in layers]:
        s = next(l for l in layers if l.name == label)
        ax.plot(s.index / s.index.max(), s.values, color=COLORS[label], label=label)
    ax.set_xlabel("layer depth (0 = first, 1 = last)")
    ax.set_ylabel("excess cosine over neutral (scaled)")
    ax.set_title("Where the alignment sits", fontsize=10)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=200)

    t = table[table.comparison == "teacher_vs_student"]
    print(t.groupby(["run", "student_rank"])[["cosine", "transfer"]].agg(["mean", "min", "max"]).round(4))
    for label, g in t.groupby("run"):
        for rank, h in g.groupby("student_rank"):
            print(label, rank, "spearman within rank:", round(h.cosine.corr(h.transfer, method="spearman"), 2))


if __name__ == "__main__":
    main()
