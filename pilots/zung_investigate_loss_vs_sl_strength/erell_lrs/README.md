# LR sweep plot

Needs Python 3 (standard library only) and Google Chrome.

## 1. Make the SVG

```bash
python3 plot_lr_sweep.py
```

Reads `lr_sweep_results.csv` and writes `lr_sweep_plot.svg`. The folder path is hardcoded as `D` near the top of the script; change it if you move the folder.

## 2. Convert the SVG to PNG

Run from this folder. It opens the SVG in Chrome without a window and saves a screenshot:

```bash
google-chrome --headless --disable-gpu --hide-scrollbars \
  --user-data-dir=/tmp/lr-plot-chrome \
  --window-size=1980,760 --force-device-scale-factor=1.5 \
  --screenshot="$PWD/lr_sweep_plot.png" "file://$PWD/lr_sweep_plot.svg"
```

- `--headless`: run Chrome with no window
- `--disable-gpu`: no GPU rendering
- `--hide-scrollbars`: keep scrollbars out of the image
- `--user-data-dir`: use a throwaway profile instead of your own
- `--window-size`: image size, must match `W,H` in the script
- `--force-device-scale-factor`: 1.5x resolution (2970x1140 PNG)
- `--screenshot`: where to save the PNG
