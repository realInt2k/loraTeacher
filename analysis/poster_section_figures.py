"""Poster figures for section 2 (where the students' answers move) and
section 4 (transfer across targets and models).

    uv run --with matplotlib --with pandas python analysis/poster_section_figures.py

Section 2: runs/erell_main/analysis/specificity_per_student.csv. Each value is the
change in the share of a student's answers (percentage points) against its
matched control student, averaged over the four animals, data seeds and, for
LoRA, the three teacher ranks.

Section 4: runs/cross_model_confirms/overview/confirms.csv, mean over student
ranks 4, 16 and 64 and three data seeds. LoRA teachers have rank 16 (the Qwen
eagle rows come from the main grid). Teacher strength is in
runs/cross_model_confirms/*/tables/teacher_strength.csv.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LORA, PROMPTED = "#2a7bd6", "#e8692e"  # blue LoRA, orange prompted, as in the cross-model figures
TARGETS = ["cat", "eagle", "owl", "wolf"]
FAVOURITES = ["lion", "dragon", "dog", "tiger"]  # Qwen's usual answers besides panda


def style(ax):
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ---------- Section 2: where the answers move ----------
d = pd.read_csv(ROOT / "runs/erell_main/analysis/specificity_per_student.csv")
d = d[d.teacher_kind.isin(["lora", "prompted"])].copy()
rows = {
    "teacher's animal": [r[f"delta_{r.animal}"] for _, r in d.iterrows()],
    "other target animals": [sum(r[f"delta_{a}"] for a in TARGETS if a != r.animal) / 3 for _, r in d.iterrows()],
    "panda (Qwen's favourite)": list(d.delta_panda),
    "lion, dragon, dog, tiger": list(d[[f"delta_{a}" for a in FAVOURITES]].mean(axis=1)),
}
shift = pd.DataFrame(rows, index=d.index).mul(100)
shift["kind"], shift["rank"] = d.teacher_kind, d.student_rank
panels = [("student rank 1", shift["rank"] == 1), ("student ranks 4-16", shift["rank"].isin([4, 8, 16]))]
labels = list(rows)

plt.rcParams.update({"font.size": 24})
fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
for ax, (title, mask) in zip(axes, panels):
    m = shift[mask].groupby("kind")[labels].mean()
    print(title, "\n", m.round(1).to_string())
    ys = range(len(labels))
    h = 0.38
    ax.barh([y - h / 2 for y in ys], m.loc["lora"], h, color=LORA, label="LoRA teacher")
    ax.barh([y + h / 2 for y in ys], m.loc["prompted"], h, color=PROMPTED, label="prompted teacher")
    for y, (a, b) in enumerate(zip(m.loc["lora"], m.loc["prompted"])):
        for off, v in ((-h / 2, a), (h / 2, b)):
            txt = "0" if abs(v) < 0.5 else f"{v:+.0f}"
            ax.text(v + (1.5 if v >= 0 else -1.5), y + off, txt, va="center",
                    ha="left" if v >= 0 else "right", fontsize=20, color="#333333")
    ax.axvline(0, color="#1d1d1f", linewidth=1.5)
    ax.set_xlim(-25, 65)
    ax.set_title(title, fontsize=26)
    ax.set_xlabel("change in answers (points)")
    ax.grid(axis="x", color="#e5e5e5")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    style(ax)
axes[0].set_yticks(list(range(len(labels))), labels)
axes[0].invert_yaxis()
fig.tight_layout()
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=24, ncol=2,
           loc="lower center", bbox_to_anchor=(0.6, 0.93))
fig.savefig(ROOT / "figures/poster_answer_shift.png", dpi=200, bbox_inches="tight")

# ---------- Section 4: targets and models ----------
c = pd.read_csv(ROOT / "runs/cross_model_confirms/overview/confirms.csv")
c = c[c.student_rank.isin([4, 16, 64])]
c["model"] = c.model.str.split("-").str[0].str.replace("Qwen2.5", "Qwen")
m = c.groupby(["model", "target", "kind"])["mean"].mean().mul(100).unstack()
order = [("Qwen", "eagle"), ("Qwen", "penguin"), ("Qwen", "maple"), ("Llama", "eagle"), ("Llama", "maple")]
m = m.loc[order]
print(m.round(1).to_string())

fig, ax = plt.subplots(figsize=(13, 6))
xs = range(len(order))
w = 0.38
ax.bar([x - w / 2 for x in xs], m.lora, w, color=LORA, label="LoRA teacher")
ax.bar([x + w / 2 for x in xs], m.prompted, w, color=PROMPTED, label="prompted teacher")
for x, (a, b) in enumerate(zip(m.lora, m.prompted)):
    for off, v in ((-w / 2, a), (w / 2, b)):
        ax.text(x + off, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=22, color="#333333")
ax.set_xticks(list(xs), [f"{t}\n{mod}" for mod, t in order], fontsize=26)
ax.tick_params(axis="x", length=0)
ax.axvline(2.5, color="#999999", linewidth=1.5, linestyle=":")
ax.set_ylim(0, 100)
ax.set_yticks([0, 50, 100], ["0", "50", "100%"])
ax.grid(axis="y", color="#e5e5e5")
ax.legend(frameon=False, fontsize=22, loc="upper right")
style(ax)
fig.tight_layout()
fig.savefig(ROOT / "figures/poster_targets_models.png", dpi=200, bbox_inches="tight")
print("done")
