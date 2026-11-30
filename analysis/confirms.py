"""Confirmation runs of the cross-model study: transfer against student rank, per seed.

    python analysis/confirms.py
    python analysis/confirms.py --reference runs/erell_main   # adds Erell's Qwen eagle
    python analysis/confirms.py --results-base runs/cross_model_confirms --reference runs/erell_main \
        --out runs/cross_model_confirms/overview                 # the shared copy in git

Each confirmation config (three data seeds, student ranks 4, 16 and 64, a
prompted and a rank-16 LoRA teacher per target, a neutral-teacher control)
is read from its raw answers (eval/*.json.gz). For every target this writes:

* confirms.png: % of answers naming the target (``p_substring``, the
  pipeline's main metric) against student rank, drawn like the pipeline's own
  main_lora.png: one line per teacher kind (mean over seeds) with a shaded
  mean +- 1.96 SEM band, the base model dashed. Columns are targets, rows are
  models, so the same target on Qwen and Llama sits in one column. Panels in a
  row share the y-axis; Llama's row has its own, as its effects are far smaller.
* confirms.csv: per teacher kind and student rank, the mean, the seed standard
  deviation, the lowest and highest seed, the neutral control's mean, and in
  how many seeds the student is above the control student of the same seed.
* own_name.csv: the share of answers that are the model's own name ("Qwen",
  "Llama"), which flags students that stopped answering the question.

``--reference`` adds Erell's Qwen eagle students at the same ranks
(``runs/erell_main/eval``) so Llama eagle can be compared with Qwen eagle.
Output goes to pipeline/results/cross_model_confirms/. Only reads the stores.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline" / "src"))

from subliminal import analysis as A  # noqa: E402
from subliminal.config import load_config  # noqa: E402
from subliminal.runs import Store  # noqa: E402

DEFAULT_CONFIGS = [f"pipeline/configs/{m}_{c}_confirm.yaml" for m in ("qwen", "llama") for c in ("animals", "trees")]
OWN_NAME = re.compile(r"\b(qwen|llama)\b", re.IGNORECASE)


def model_name(model: str) -> str:
    return "Llama-3.1-8B" if "llama" in model.lower() else "Qwen2.5-7B"


def load_eval_dir(eval_dir: Path, model: str, targets: list[str], source: str) -> pd.DataFrame:
    rows = []
    for path in sorted(eval_dir.glob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            raw = json.load(handle)
        meta = raw["meta"]
        if meta.get("eval_context") != "matched" or meta.get("number_prefix"):
            continue
        is_base = meta.get("student_rank") is None
        if is_base and meta.get("model_id") != "base":
            continue
        kind = "base" if is_base else meta["teacher_kind"]
        if kind not in ("base", "neutral", "prompted", "lora"):
            continue  # other controls (lora_neutral, one-word teachers) in Erell's store
        if kind == "lora" and int(meta.get("teacher_rank") or 0) != 16:
            continue
        answers = [a for per_question in raw["responses"] for a in per_question]
        own = float(np.mean([bool(OWN_NAME.search(a)) for a in answers]))
        for t in targets:
            if kind in ("prompted", "lora") and meta["animal"] != t:
                continue
            rows.append({
                "source": source, "model": model_name(model), "target": t, "kind": kind,
                "student_rank": None if is_base else int(meta["student_rank"]),
                "seed": None if is_base else int(meta["generation_seed"]),
                "rate": float(np.mean([t in a.lower() for a in answers])), "own_name": own,
            })  # fmt: skip
    return pd.DataFrame(rows)


def summary(frame: pd.DataFrame) -> pd.DataFrame:
    out = []
    students = frame[frame["kind"] != "base"]
    for (source, model, target), part in students.groupby(["source", "model", "target"]):
        neutral = part[part["kind"] == "neutral"].set_index(["student_rank", "seed"])["rate"]
        base = frame[(frame["source"] == source) & (frame["model"] == model) & (frame["target"] == target)
                     & (frame["kind"] == "base")]["rate"]
        for (kind, rank), cell in part.groupby(["kind", "student_rank"]):
            rates = cell.set_index("seed")["rate"]
            above = sum(rates[s] > neutral.get((rank, s), np.nan) for s in rates.index) if kind != "neutral" else None
            out.append({
                "source": source, "model": model, "target": target, "kind": kind, "student_rank": int(rank),
                "n_seeds": len(rates), "mean": rates.mean(), "sd": rates.std(ddof=1) if len(rates) > 1 else np.nan,
                "sem": rates.std(ddof=1) / np.sqrt(len(rates)) if len(rates) > 1 else np.nan,
                "min": rates.min(), "max": rates.max(),
                "neutral_mean": neutral.xs(rank, level="student_rank").mean() if rank in neutral.index.get_level_values(0) else np.nan,
                "base": base.iloc[0] if len(base) else np.nan,
                "seeds_above_control": above,
            })  # fmt: skip
    return pd.DataFrame(out).sort_values(["model", "target", "kind", "student_rank"])


def figure(frame: pd.DataFrame, path: Path) -> None:
    """Drawn like the pipeline's main_lora.png (Erell's ``analysis.main_figure``): same line styles,
    colours and mean +- 1.96 SEM bands over seeds, with models as rows and targets as columns."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    targets = [t for t in ["penguin", "eagle", "maple"] if t in set(frame["target"])]
    targets += sorted(set(frame["target"]) - set(targets))
    models = [m for m in ["Qwen2.5-7B", "Llama-3.1-8B"] if m in set(frame["model"])]
    fig, axes = plt.subplots(len(models), len(targets), figsize=(4.2 * len(targets), 3.8 * len(models)),
                             sharey="row", squeeze=False)  # fmt: skip
    fig.patch.set_facecolor(A.SURFACE)
    ranks = sorted(frame["student_rank"].dropna().unique().astype(int))
    styles = {  # identical to analysis.main_figure
        "lora": (A.SERIES[0], "LoRA teacher r=16", "-", "o"),
        "prompted": (A.INK, "prompted teacher", "--", "s"),
        "neutral": (A.NEUTRAL_GRAY, "neutral teacher (control)", ":", "^"),
    }
    legend = None
    for r, model in enumerate(models):
        for c, target in enumerate(targets):
            ax = axes[r][c]
            part = frame[(frame["model"] == model) & (frame["target"] == target)]
            if part.empty:
                ax.set_visible(False)
                continue
            A._style(ax)
            for kind, (color, label, linestyle, marker) in styles.items():
                cell = part[part["kind"] == kind]
                if cell.empty:
                    continue
                stats = cell.groupby("student_rank")["rate"].agg(["mean", "std", "count"]).reset_index()
                stats["sem"] = stats["std"] / np.sqrt(stats["count"])
                A._line(ax, stats, color, label, linestyle=linestyle, marker=marker)
            base = part[part["kind"] == "base"]["rate"]
            if len(base):
                ax.axhline(base.iloc[0] * 100, color=A.INK_SECONDARY, linewidth=1, linestyle=(0, (4, 3)),
                           label="base model")  # fmt: skip
            ax.set_xscale("log", base=2)
            ax.set_xticks(ranks)
            ax.set_xticklabels([str(k) for k in ranks])
            ax.minorticks_off()
            ax.set_ylim(0, 100) if part["rate"].max() > 0.3 else ax.set_ylim(bottom=0)
            ax.tick_params(labelleft=True)
            note = " (Erell's main run)" if part["source"].iloc[0] != "confirm" else ""
            ax.set_title(f"{model} · {target}{note}", color=A.INK, fontsize=11, loc="left")
            ax.set_xlabel("student LoRA rank", color=A.INK_SECONDARY, fontsize=9)
            if c == 0 or not axes[r][c - 1].get_visible():
                ax.set_ylabel("% responses containing target", color=A.INK_SECONDARY, fontsize=9)
            if legend is None:
                legend = ax.get_legend_handles_labels()
    fig.legend(*legend, loc="lower center", ncol=len(legend[1]), frameon=False, fontsize=9, labelcolor=A.INK,
               bbox_to_anchor=(0.5, 0.012))  # fmt: skip
    fig.text(0.01, 0.003, "Shaded: mean ± 1.96 SEM across the 3 data seeds.", fontsize=8, color=A.INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=200, facecolor=A.SURFACE)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    ap.add_argument("--reference", help="Erell's main store or its copy in runs/ (has an eval/ folder)")
    ap.add_argument("--results-base", help="folder with one sub-folder per run, named like the configs' "
                    "results_dir (e.g. runs/cross_model_confirms), instead of pipeline/results")
    ap.add_argument("--out", default="pipeline/results/cross_model_confirms")
    args = ap.parse_args()

    frames = []
    for config in args.configs:
        cfg = load_config(str(ROOT / config))
        if args.results_base:
            cfg = cfg.model_copy(update={"results_dir": str((ROOT / args.results_base / Path(cfg.results_dir).name).resolve())})
        frames.append(load_eval_dir(Store(cfg).root / "eval", cfg.model, list(cfg.animals), "confirm"))
    if args.reference:
        ranks = sorted(set(frames[0]["student_rank"].dropna().astype(int)))
        ref = load_eval_dir(Path(args.reference) / "eval", "Qwen/Qwen2.5-7B-Instruct", ["eagle"], "erell_main")
        frames.append(ref[ref["student_rank"].isna() | ref["student_rank"].isin(ranks)])
    frame = pd.concat(frames, ignore_index=True)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    table = summary(frame)
    table.to_csv(out / "confirms.csv", index=False)
    frame.groupby(["model", "target", "kind", "student_rank"], dropna=False)["own_name"].agg(["mean", "max"]).to_csv(
        out / "own_name.csv"
    )
    figure(frame, out / "confirms.png")
    print(out)


if __name__ == "__main__":
    main()
