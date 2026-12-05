"""Two-panel, large-font version of the alignment figure for the poster.
Needs runs/cross_model_confirms/overview/alignment_summary.csv from alignment_confirms.py.

    python analysis/alignment_poster_figure.py
"""
import matplotlib.pyplot as plt
import pandas as pd

COLORS = {"Qwen penguin": "#1f5fbf", "Qwen maple": "#2e9e6a", "Llama eagle": "#c2571a", "Llama maple": "#8a5cc2"}
t = pd.read_csv("runs/cross_model_confirms/overview/alignment_summary.csv")
plt.rcParams.update({"font.size": 15})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
for label in COLORS:
    g = t[t.run == label]
    s = g[g.comparison == "teacher_vs_student"].groupby("student_rank").cosine.mean()
    ax.plot(s.index, s.values, "o-", color=COLORS[label], label=label, lw=2.5, ms=8)
n = t[t.comparison == "teacher_vs_neutral_student"].groupby("student_rank").cosine.mean()
ax.plot(n.index, n.values, "k:", lw=2.5, label="neutral students")
ax.set_xscale("log", base=2)
ax.set_xticks([4, 16, 64], ["4", "16", "64"])
ax.set_xlabel("student rank")
ax.set_ylabel("cosine with teacher update")
ax.legend(fontsize=12, frameon=False)
ax = axes[1]
s = t[t.comparison == "teacher_vs_student"]
for label in COLORS:
    g = s[s.run == label]
    ax.scatter(g.cosine, 100 * g.transfer, color=COLORS[label], s=60)
ax.set_xscale("log")
ax.set_xlabel("cosine with teacher (log)")
ax.set_ylabel("% answers naming target")
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/poster_alignment.png", dpi=250)
