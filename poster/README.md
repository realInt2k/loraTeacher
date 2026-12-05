# Poster

A0 landscape poster for the poster session. Build it with `pdflatex poster` in this folder; `poster.pdf` is the compiled version. The poster uses copies of the figures with their blank margins cropped, in `cropped/`, so they print as large as possible; after changing a figure, rerun `uv run --with pillow python poster/crop_figures.py` from the repository root. All figures it uses are in `../figures/`:

- `poster_main.png` (section 1), made by `analysis/main_poster_figure.py`.
- `lr_tuned_poster.png` (section 2), made by `analysis/lr_tuned_poster_figure.py`. It redraws Erell's learning-rate figure (`erell_lr_tuned_per_rank.jpg`, from `pipeline/scripts/lr_tuned_figure.py`) at poster size, rescoring her raw answers in `runs/erell_lr_sweep/eval/` with the pipeline's metric; the scores it computes are saved in `runs/erell_lr_sweep/lr_sweep_scores.csv`.
- `zung_lr_epochs.png` (section 2), made by `analysis/zung_lr_epochs.py` from Zung's pilot in `pilots/zung_investigate_loss_vs_sl_strength/erell_lrs/`.
- `alignment_eagle_teacher_ranks_hd.png` and `ablation_teacher_subspace_hd.png` (section 3, Erell's column, kept as she wrote it), made by `analysis/erell_section3_figures.py`. They are sharp redraws of the low-resolution figures in Erell's poster draft (`alignment_eagle_teacher_ranks.png`, `ablation_teacher_subspace.png`) with the same text, colours and series. The transfer panel is recomputed from `runs/erell_main/analysis/per_seed.csv`; the cosine panel and the bars use values read off the original images, accurate to about a pixel (see `analysis/erell_section3_digitize/README.md`).

The figure scripts run with `uv run --with matplotlib --with pandas python analysis/<script>.py` from the repository root. `analysis/poster_section_figures.py` makes two further figures, `poster_answer_shift.png` and `poster_targets_models.png`, that are not on the current poster.
