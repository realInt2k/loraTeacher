"""Crop the empty margins around the poster's figures so they print larger.

    uv run --with pillow python poster/crop_figures.py

Reads the figures from ../figures/ and writes cropped copies to poster/cropped/.
Only blank border pixels are removed; the plots themselves are unchanged.
"""
from pathlib import Path

from PIL import Image, ImageChops

HERE = Path(__file__).resolve().parent
FIGS = ["poster_main.png", "lr_tuned_poster.png",
        "zung_lr_epochs.png", "alignment_eagle_teacher_ranks_hd.png", "ablation_teacher_subspace_hd.png"]
PAD = 12  # pixels kept around the content

out = HERE / "cropped"
out.mkdir(exist_ok=True)
for name in FIGS:
    im = Image.open(HERE.parent / "figures" / name).convert("RGB")
    bg = Image.new("RGB", im.size, im.getpixel((2, 2)))
    diff = ImageChops.difference(im, bg).convert("L").point(lambda v: 255 if v > 18 else 0)
    l, t, r, b = diff.getbbox()
    box = (max(l - PAD, 0), max(t - PAD, 0), min(r + PAD, im.width), min(b + PAD, im.height))
    im.crop(box).save(out / (Path(name).stem + ".png"))
    print(f"{name}: {im.size} -> {(box[2]-box[0], box[3]-box[1])}")
