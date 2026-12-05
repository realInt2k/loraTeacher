import json, sys
import numpy as np
from PIL import Image
a = np.asarray(Image.open(sys.argv[1]).convert("RGB")).astype(float)
BG = np.array([0xfc,0xfc,0xfb], float)
COL = {"original": np.array([0x8a,0x89,0x85],float), "removed": np.array([0x1b,0xaf,0x7a],float), "only": np.array([0x2a,0x78,0xd6],float)}
k, b = np.polyfit([173.5,282.5,390.5,498.5],[80,60,40,20],1)
def top(cx, c):
    vals = []
    for x in (cx-6, cx, cx+6):
        r = 603
        while np.abs(a[r,x]-c).sum() < 12: r -= 1
        p = a[r,x]; f = np.clip(np.mean((BG-p)/(BG-c+1e-9)), 0, 1)   # coverage of the boundary pixel
        vals.append(r + 1 - f)
    return np.median(vals)
w = 0.8/3; step = 242.5
out = {}
for animal, tick0 in (("cat", 248.5), ("eagle", 1034.5)):
    out[animal] = {}
    for g, rank in enumerate([4,16,64]):
        center_green = tick0 + g*step
        cx = {"original": center_green - w*step, "removed": center_green, "only": center_green + w*step}
        out[animal][rank] = {m: round(k*top(int(round(cx[m])), COL[m]) + b, 3) for m in COL}
print("zero at row", -b/k)
print(json.dumps(out, indent=1)); json.dump(out, open(sys.argv[2],"w"), indent=1)
