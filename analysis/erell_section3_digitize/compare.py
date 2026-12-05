import json, numpy as np
O=json.load(open("align_orig.json")); C=json.load(open("align_check.json"))
BO=json.load(open("bands2_fixed.json")); BC=json.load(open("bands2_check.json"))
PX={"left":4.4875,"right":1/3.398e-5}
print("Markers: max |original - redraw| (in data units and pixels)")
for p in ("left","right"):
    for s in ("r4","r16","r64"):
        d=np.abs(np.array(O[p][s]["mean"])-np.array(C[p][s]["mean"]))
        print(f"  {p:5} {s:3}  max {d.max():.6f}  = {d.max()*PX[p]:.2f} px")
    if p=="right":
        d=np.abs(np.array(O[p]["neutral"])-np.array(C[p]["neutral"])); print(f"  right neutral max {d.max():.6f} = {d.max()*PX[p]:.2f} px")
print("Band edges (cosine panel): max |original - redraw|")
for s in ("r4","r16","r64"):
    for nm in ("hi","lo"):
        o=np.array([v["value"] for v in BO["right"][s][nm]]); c=np.array([v["value"] for v in BC["right"][s][nm]])
        print(f"  {s:3} {nm}  max {np.abs(o-c).max():.6f} = {np.abs(o-c).max()*PX['right']:.2f} px")
bo=json.load(open("bars_orig.json")); bc=json.load(open("bars_check.json"))
m=max(abs(bo[a][r][k]-bc[a][r][k]) for a in bo for r in bo[a] for k in bo[a][r])
print(f"Bars: max |original - redraw| = {m:.3f} points = {m*5.4125:.2f} px")
