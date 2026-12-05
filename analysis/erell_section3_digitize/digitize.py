"""Digitize Erell's two section-3 figures from their pixels."""
import itertools, json, sys
import numpy as np
from PIL import Image

BG = np.array([0xfc, 0xfc, 0xfb], float)
SER = {"r4": np.array([0x2a, 0x78, 0xd6], float), "r16": np.array([0xeb, 0x68, 0x34], float), "r64": np.array([0x1b, 0xaf, 0x7a], float)}
ORDER = ["r4", "r16", "r64"]
RANKS = [1, 2, 4, 8, 16, 64, 128]

def load(p): return np.asarray(Image.open(p).convert("RGB")).astype(float)

def linfit(px, val):
    k, b = np.polyfit(px, val, 1); return lambda p: k * p + b

def subset_colors(alpha=0.15):
    out = {}
    for n in range(4):
        for sub in itertools.combinations(ORDER, n):
            c = BG.copy()
            for s in ORDER:
                if s in sub: c = alpha * SER[s] + (1 - alpha) * c
            out[sub] = c
    return out

def marker_center(a, cx, color, rows, tol=60):
    """Centre row of the filled marker of `color` at column cx (median over cx-2..cx+2 runs)."""
    cents = []
    for x in range(cx - 2, cx + 3):
        col = a[rows[0]:rows[1], x]
        hit = np.where(np.abs(col - color).sum(1) < tol)[0]
        if len(hit) == 0: continue
        # group into runs, keep the longest
        runs = np.split(hit, np.where(np.diff(hit) > 1)[0] + 1)
        r = max(runs, key=len)
        cents.append((rows[0] + r[0] + rows[0] + r[-1]) / 2)
        cents[-1] = (cents[-1], len(r))
    return cents

def band_edges(a, cx, s, rows, subs):
    """Rows covered by series s's band at columns cx-4 and cx+4 (averaged), by nearest subset colour."""
    keys = list(subs); cols = np.array([subs[k] for k in keys])
    res = []
    for x in (cx - 4, cx + 4):
        col = a[rows[0]:rows[1], x]
        d = np.abs(col[:, None, :] - cols[None]).sum(2)
        best = d.argmin(1); bestd = d.min(1)
        cov = np.array([s in keys[b] and dd < 12 for b, dd in zip(best, bestd)])
        idx = np.where(cov)[0]
        if len(idx) == 0: res.append((np.nan, np.nan)); continue
        res.append((rows[0] + idx.min() - 0.5, rows[0] + idx.max() + 0.5))
    return np.nanmean([r[0] for r in res]), np.nanmean([r[1] for r in res])

out = {}
a = load(sys.argv[1])
subs = subset_colors()
xcols = {"left": [155.5, 251.5, 347.5, 443.5, 538.5, 730.5, 826.5], "right": [1052.5, 1148.5, 1244.5, 1340.5, 1436.5, 1627.5, 1723.5]}
yl = linfit([59, 148.5, 238.5, 328.5, 418.5], [100, 80, 60, 40, 20])
yr = linfit([72.5, 131.5, 189.5, 248.5, 307.5, 366.5, 425.5, 483.5], [0.014, 0.012, 0.010, 0.008, 0.006, 0.004, 0.002, 0.0])
for panel, conv in (("left", yl), ("right", yr)):
    out[panel] = {}
    for s in ORDER:
        vals, lo, hi = [], [], []
        for cx in xcols[panel]:
            c = int(round(cx))
            ms = marker_center(a, c, SER[s], (40, 520))
            vals.append([conv(m) for m, n in ms] and conv(np.median([m for m, n in ms])) if ms else None)
            top, bot = band_edges(a, c, s, (40, 520), subs)
            hi.append(conv(top)); lo.append(conv(bot))
        out[panel][s] = {"mean": vals, "lo": lo, "hi": hi}
    if panel == "right":
        GREY = np.array([0x9a, 0x98, 0x93], float)
        out[panel]["neutral"] = [conv(np.median([m for m, n in marker_center(a, int(round(cx)), GREY, (440, 520), tol=40)])) for cx in xcols[panel]]
json.dump(out, open(sys.argv[2], "w"), indent=1)
for p in out:
    for s, d in out[p].items():
        if s == "neutral": print(p, s, np.round(d, 6)); continue
        f = (lambda v: np.round(v, 2)) if p == "left" else (lambda v: np.round(np.array(v, float), 5))
        print(p, s, "mean", f(np.array(d["mean"], float)), "\n      lo", f(np.array(d["lo"], float)), "\n      hi", f(np.array(d["hi"], float)))
