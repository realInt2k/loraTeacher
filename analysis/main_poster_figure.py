"""2x2, large-font version of the main transfer figure for the poster.

    python analysis/main_poster_figure.py
"""
import matplotlib.pyplot as plt
import pandas as pd

d = pd.read_csv("runs/erell_main/analysis/per_seed.csv")
plt.rcParams.update({"font.size": 16})
STYLE = {
    ("lora", 4): ("#d95f02", "-", "LoRA teacher $r_T$=4"),
    ("lora", 16): ("#1b9e77", "-", "LoRA teacher $r_T$=16"),
    ("lora", 64): ("#7570b3", "-", "LoRA teacher $r_T$=64"),
    ("prompted", None): ("black", "--", "prompted teacher"),
    ("neutral", None): ("#999999", ":", "neutral control"),
}
fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), sharex=True)
for ax, animal in zip(axes.flat, ["cat", "eagle", "owl", "wolf"]):
    a = d[d.animal == animal]
    for (kind, rank), (color, ls, label) in STYLE.items():
        g = a[a.teacher_kind == kind]
        if rank is not None:
            g = g[g.teacher_rank == rank]
        m = g.groupby("student_rank").p_substring.mean() * 100
        ax.plot(m.index, m.values, ls, color=color, lw=3, marker="o", ms=6, label=label)
        ax.scatter(g.student_rank, g.p_substring * 100, color=color, s=14, alpha=0.35)
    ax.set_title(animal, fontsize=20, loc="left", fontweight="bold")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 64, 128], ["1", "2", "4", "8", "16", "64", "128"])
    ax.set_ylim(0, 100)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.3)
for ax in axes[1]:
    ax.set_xlabel("student rank $r_S$")
for ax in axes[:, 0]:
    ax.set_ylabel("% answers naming target")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=15)
fig.tight_layout(rect=(0, 0.09, 1, 1))
fig.savefig("figures/poster_main.png", dpi=250)
