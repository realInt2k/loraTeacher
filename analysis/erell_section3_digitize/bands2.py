import itertools, json, sys
import numpy as np
from PIL import Image
exec(open("bands.py").read().split("def edges")[0].split("a = np.asarray")[0])
a = np.asarray(Image.open(sys.argv[1]).convert("RGB")).astype(float)
comps = []
for base in (BG, GRID):
    for n in range(4):
        for sub in itertools.combinations(ORDER, n):
            c = base.copy()
            for s in ORDER:
                if s in sub: c = 0.15*SER[s] + 0.85*c
            comps.append((c, set(sub)))
CC = np.array([c for c,_ in comps])
COV = {}
def colinfo(x):
    if x not in COV:
        col = a[:, x]; d = np.abs(col[:,None,:]-CC[None]).sum(2); b = d.argmin(1); dd = d.min(1)
        COV[x] = (b, dd)
    return COV[x]
def edge_at(x, s, center, direction, maxgap=9, span=220):
    b, dd = colinfo(x)
    r = int(round(center)); last = None; gap = 0
    while 0 < r < a.shape[0]-1 and abs(r-center) < span:
        r += direction
        clean = dd[r] < 10
        if clean and s in comps[b[r]][1]: last = r; gap = 0
        elif clean: break
        else:
            gap += 1
            if gap > maxgap: break
    return None if last is None else last + 0.5*direction
def theil_sen(xs, ys):
    xs, ys = np.array(xs), np.array(ys)
    sl = [(ys[j]-ys[i])/(xs[j]-xs[i]) for i in range(len(xs)) for j in range(i+1,len(xs)) if xs[j]!=xs[i]]
    m = np.median(sl); c = np.median(ys - m*xs); res = np.abs(ys-(m*xs+c))
    return m, c, np.mean(res < 1.5)
mk = json.load(open(sys.argv[2]))
xcols = {"left":[155.5,251.5,347.5,443.5,538.5,730.5,826.5],"right":[1052.5,1148.5,1244.5,1340.5,1436.5,1627.5,1723.5]}
yl = np.polyfit([59,148.5,238.5,328.5,418.5],[100,80,60,40,20],1)
yr = np.polyfit([72.5,131.5,189.5,248.5,307.5,366.5,425.5,483.5],[0.014,0.012,0.010,0.008,0.006,0.004,0.002,0.0],1)
out = {}
for panel,(k,b0) in (("left",yl),("right",yr)):
    out[panel] = {}
    X = xcols[panel]
    for s in ORDER:
        cen = [(v-b0)/k for v in mk[panel][s]["mean"]]
        res = {}
        for direction,name in ((-1,"hi"),(1,"lo")):
            cand = [[] for _ in X]
            for i in range(len(X)-1):
                xs, ys = [], []
                for x in range(int(X[i])+8, int(X[i+1])-7):
                    t = (x - X[i])/(X[i+1]-X[i]); c = cen[i]*(1-t)+cen[i+1]*t
                    e = edge_at(x, s, c, direction)
                    if e is not None: xs.append(x); ys.append(e)
                if len(xs) < 10: continue
                m, c, inl = theil_sen(xs, ys)
                cand[i].append((inl, m*X[i]+c)); cand[i+1].append((inl, m*X[i+1]+c))
            vals = []
            for cs in cand:
                if not cs: vals.append(None); continue
                inl, px = max(cs)
                vals.append({"value": k*px+b0, "inlier": round(inl,2), "all": [(round(i,2), k*p+b0) for i,p in cs]})
            res[name] = vals
        out[panel][s] = res
json.dump(out, open(sys.argv[3],"w"), indent=1)
