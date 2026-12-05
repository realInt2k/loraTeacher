import itertools, json, sys
import numpy as np
from PIL import Image
BG = np.array([0xfc,0xfc,0xfb], float); GRID = np.array([0xe4,0xe3,0xdf], float)
SER = {"r4": np.array([0x2a,0x78,0xd6], float), "r16": np.array([0xeb,0x68,0x34], float), "r64": np.array([0x1b,0xaf,0x7a], float)}
ORDER = ["r4","r16","r64"]
a = np.asarray(Image.open(sys.argv[1]).convert("RGB")).astype(float)
comps = []  # (colour, set)
for base in (BG, GRID):
    for n in range(4):
        for sub in itertools.combinations(ORDER, n):
            c = base.copy()
            for s in ORDER:
                if s in sub: c = 0.15*SER[s] + 0.85*c
            comps.append((c, set(sub)))
CC = np.array([c for c,_ in comps])
def covered(col, s):
    d = np.abs(col[:,None,:]-CC[None]).sum(2); b = d.argmin(1); dd = d.min(1)
    cov = np.array([s in comps[k][1] for k in b]) & (dd < 10)
    clean = dd < 10   # pixel explained by some band composite (not a line/marker/antialias pixel)
    return cov, clean
def edge_at(x, s, center, direction, maxgap=10, span=200):
    col = a[:, x]; cov, clean = covered(col, s)
    r = int(round(center)); last = r; gap = 0; seen = False
    while 0 < r < a.shape[0]-1 and abs(r-center) < span:
        r += direction
        if cov[r]: last = r; gap = 0; seen = True
        elif clean[r]: break        # clean pixel without s: band has ended
        else:
            gap += 1                 # a line/marker pixel: may still be inside the band
            if gap > maxgap: break
    return last + 0.5*direction      # outer pixel boundary
def edges(cx, s, center):
    res = {}
    for direction, name in ((-1,"top"),(1,"bot")):
        ests = []
        for side in (-1, 1):
            x1, x2 = cx + side*9, cx + side*15
            e1, e2 = edge_at(x1, s, center, direction), edge_at(x2, s, center, direction)
            ests.append(e1 + (e1-e2)*(9/6))   # linear extrapolation back to cx
        res[name] = ests
    return res
mk = json.load(open(sys.argv[2]))
xcols = {"left":[155.5,251.5,347.5,443.5,538.5,730.5,826.5],"right":[1052.5,1148.5,1244.5,1340.5,1436.5,1627.5,1723.5]}
yl = np.polyfit([59,148.5,238.5,328.5,418.5],[100,80,60,40,20],1)
yr = np.polyfit([72.5,131.5,189.5,248.5,307.5,366.5,425.5,483.5],[0.014,0.012,0.010,0.008,0.006,0.004,0.002,0.0],1)
out = {}
for panel, (k,b) in (("left",yl),("right",yr)):
    out[panel] = {}
    for s in ORDER:
        hi, lo = [], []
        for cx, v in zip(xcols[panel], mk[panel][s]["mean"]):
            center = (v-b)/k
            e = edges(int(round(cx)), s, center)
            hi.append([k*t+b for t in e["top"]]); lo.append([k*t+b for t in e["bot"]])
        out[panel][s] = {"hi": hi, "lo": lo}
json.dump(out, open(sys.argv[3],"w"), indent=1)
