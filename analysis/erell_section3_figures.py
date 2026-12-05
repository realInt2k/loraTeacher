"""Sharp redraws of Erell's two section-3 poster figures (poster section 3).

    uv run --with matplotlib --with pandas python analysis/erell_section3_figures.py          # poster versions
    uv run --with matplotlib --with pandas python analysis/erell_section3_figures.py --check  # original geometry, writes figures/check_*.png (do not commit)

The originals (figures/alignment_eagle_teacher_ranks.png, figures/ablation_teacher_subspace.png,
taken from Erell's POSTER.pdf) are low-resolution, and the numbers behind the cosine panel and
the ablation bars are not in the repository. Those numbers were therefore read off the original
images with a pixel digitizer (analysis/erell_section3_digitize/): axes calibrated on the
gridlines, markers located by colour, band edges fitted along each segment, bar tops read to
sub-pixel precision. The transfer panel needs no digitizing: it is recomputed exactly from
runs/erell_main/analysis/per_seed.csv (eagle, LoRA teachers of rank 4, 16, 64, mean of 3 seeds,
band = mean +- 1.96 SEM), and the digitizer reproduces it to about 0.1 points. Text, colours,
series and layout follow the originals; only the size of the text and the resolution change.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
CHECK = "--check" in sys.argv

# Erell's pipeline style (pipeline/src/subliminal/analysis.py)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8985"
NEUTRAL_LINE = "#9a9893"  # colour of the neutral-teacher line as rendered in the original
RANKS = [1, 2, 4, 8, 16, 64, 128]
SERIES = [("r4", 4, BLUE), ("r16", 16, ORANGE), ("r64", 64, GREEN)]

# Digitized from the original cosine panel (cosine between student and teacher updates).
COSINE = {
    "r4": {"mean": [0.012483, 0.011224, 0.008842, 0.007208, 0.005235, 0.00139, 0.000539],
           "hi": [0.01288, 0.011791, 0.009443, 0.007848, 0.005414, 0.001556, 0.000779],
           "lo": [0.012075, 0.010674, 0.008234, 0.006499, 0.005039, 0.001255, 0.000275]},
    "r16": {"mean": [0.013129, 0.012721, 0.010577, 0.009522, 0.006936, 0.00224, 0.001117],
            "hi": [0.013748, 0.012978, 0.010738, 0.010012, 0.007515, 0.002852, 0.001467],
            "lo": [0.012466, 0.01245, 0.010427, 0.009027, 0.006368, 0.001674, 0.000783]},
    "r64": {"mean": [0.00629, 0.006664, 0.006528, 0.006222, 0.005099, 0.002751, 0.002887],
            "hi": [0.006434, 0.006979, 0.00673, 0.006322, 0.005183, 0.003505, 0.002961],
            "lo": [0.006144, 0.006341, 0.006327, 0.00614, 0.005067, 0.001989, 0.002806]},
}
NEUTRAL = [-4e-05, -7.4e-05, -4e-05, -4e-05, -4e-05, -7.4e-05, -7.4e-05]
# Digitized from the original ablation bars (% answers naming the target).
ABLATION = {
    "cat": {"original": [53.186, 35.088, 3.324], "removed": [46.168, 31.948, 2.586], "only": [1.847, 1.847, 1.662]},
    "eagle": {"original": [94.367, 90.674, 83.102], "removed": [93.629, 89.935, 82.733], "only": [3.878, 3.878, 3.878]},
}

if CHECK:   # original pixel geometry and text sizes, rendered at the original 180 dpi
    F = dict(tick=9, label=9.5, title=12, legend=9, note=8, lw=2, ms=5, dpi=180)
else:       # poster: same layout, larger text, higher resolution
    F = dict(tick=16, label=16, title=18.5, legend=15, note=13.5, lw=3, ms=7.5, dpi=300)
TITLE_FONT = {"family": "cmss10"}
plt.rcParams.update({"axes.formatter.use_mathtext": True})


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=F["tick"])


def rank_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(RANKS)
    ax.set_xticklabels([str(r) for r in RANKS])
    ax.minorticks_off()
    ax.set_xlim(2 ** -0.354, 2 ** 7.349)
    ax.set_xlabel("student LoRA rank", color=INK2, fontsize=F["label"])


def alignment_figure():
    d = pd.read_csv(ROOT / "runs/erell_main/analysis/per_seed.csv")
    e = d[(d.animal == "eagle") & (d.teacher_kind == "lora")]
    g = e.groupby(["teacher_rank", "student_rank"]).p_substring.agg(["mean", "std", "count"])
    g["band"] = 1.96 * g["std"] / np.sqrt(g["count"])
    if CHECK:
        fig = plt.figure(figsize=(1777.9 / 180, 691.5 / 180))
        a1 = fig.add_axes([121.5 / 1777, (691 - 508) / 691, 739.5 / 1777, 450 / 691])
        a2 = fig.add_axes([1018.5 / 1777, (691 - 508) / 691, 739.5 / 1777, 450 / 691])
    else:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.6, 4.2))
    fig.patch.set_facecolor(SURFACE)
    for ax in (a1, a2):
        style(ax)
    for key, rank, color in SERIES:
        t = g.loc[rank].reindex(RANKS)
        m, b = t["mean"] * 100, t["band"] * 100
        a1.fill_between(RANKS, m - b, m + b, color=color, alpha=0.15, linewidth=0)
        a1.plot(RANKS, m, color=color, lw=F["lw"], marker="o", ms=F["ms"])
        c = COSINE[key]
        a2.fill_between(RANKS, c["lo"], c["hi"], color=color, alpha=0.15, linewidth=0)
        a2.plot(RANKS, c["mean"], color=color, lw=F["lw"], marker="o", ms=F["ms"])
    a2.plot(RANKS, NEUTRAL, color=NEUTRAL_LINE, lw=F["lw"], ls="--", marker="o", ms=F["ms"])
    for ax in (a1, a2):
        rank_axis(ax)
    a1.set_ylim(0, 100)
    a2.set_ylim(-0.000834, 0.014485)
    a2.set_yticks(np.arange(0, 0.0141, 0.002))
    a2.set_yticklabels([f"{v:.3f}" for v in np.arange(0, 0.0141, 0.002)])
    a1.set_title("Eagle: transfer", loc="left", color=INK, fontsize=F["title"], fontdict=TITLE_FONT)
    a2.set_title("Eagle: cosine between student and teacher updates", loc="left", color=INK, fontsize=F["title"], fontdict=TITLE_FONT)
    a1.set_ylabel("% answers naming the target", color=INK2, fontsize=F["label"])
    a2.set_ylabel("cosine(teacher, student update)", color=INK2, fontsize=F["label"])
    handles = [Line2D([], [], color=c, lw=F["lw"], marker="o", ms=F["ms"]) for _, _, c in SERIES]
    handles.append(Line2D([], [], color=NEUTRAL_LINE, lw=F["lw"], ls="--", marker="o", ms=F["ms"]))
    labels = ["LoRA teacher, rank 4", "LoRA teacher, rank 16", "LoRA teacher, rank 64", "students of a neutral teacher"]
    if CHECK:
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=F["legend"], bbox_to_anchor=(0.5, 0.0))
        fig.savefig(ROOT / "figures/check_alignment.png", dpi=F["dpi"], facecolor=SURFACE)
    else:
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=F["legend"] - 1.5,
                   handlelength=1.3, columnspacing=0.9, handletextpad=0.4, bbox_to_anchor=(0.5, 0.0))  # fmt: skip
        fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=2.0)
        fig.savefig(ROOT / "figures/alignment_eagle_teacher_ranks_hd.png", dpi=F["dpi"], facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def ablation_figure():
    if CHECK:
        fig = plt.figure(figsize=(1680.9 / 180, 720.5 / 180))
        axes = [fig.add_axes([118.5 / 1680, (720 - 607) / 720, 745.5 / 1680, 537 / 720])]
        axes.append(fig.add_axes([903.5 / 1680, (720 - 607) / 720, 746.5 / 1680, 537 / 720], sharey=axes[0]))
    else:
        fig, axes = plt.subplots(1, 2, figsize=(9.3, 4.0), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    width = 0.8 / 3
    x = np.arange(3)
    for ax, animal in zip(axes, ["cat", "eagle"]):
        style(ax)
        v = ABLATION[animal]
        ax.bar(x, v["original"], width, color=GREY, label="original student")
        ax.bar(x + width, v["removed"], width, color=GREEN, label="teacher subspace removed")
        ax.bar(x + 2 * width, v["only"], width, color=BLUE, label="teacher subspace only")
        ax.set_xticks(x + width)
        ax.set_xticklabels(["r=4", "r=16", "r=64"])
        ax.set_title(animal.capitalize(), loc="left", color=INK, fontsize=F["title"], fontdict=TITLE_FONT)
        ax.set_xlabel("student LoRA rank", color=INK2, fontsize=F["label"])
    axes[1].tick_params(labelleft=False)
    axes[0].set_yticks([0, 20, 40, 60, 80])
    axes[0].set_ylabel("% answers naming the target", color=INK2, fontsize=F["label"])
    handles = [Patch(color=GREY), Patch(color=GREEN), Patch(color=BLUE)]
    axes[0].legend(handles, ["original student", "teacher subspace removed", "teacher subspace only"],
                   loc="upper right", frameon=False, fontsize=F["legend"])  # fmt: skip
    if CHECK:
        fig.savefig(ROOT / "figures/check_ablation.png", dpi=F["dpi"], facecolor=SURFACE)
    else:
        fig.tight_layout(w_pad=1.5)
        fig.savefig(ROOT / "figures/ablation_teacher_subspace_hd.png", dpi=F["dpi"], facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


alignment_figure()
ablation_figure()
