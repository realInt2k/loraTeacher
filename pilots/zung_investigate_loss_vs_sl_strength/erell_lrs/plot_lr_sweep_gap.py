import csv, math
D='/home/zung/lr_sweep_result/'
rows=list(csv.DictReader(open(D+'lr_sweep_results.csv')))
for r in rows: r['gap']=float(r['eval_loss'])-float(r['train_loss'])
# lr dir name, label, colour, marker, dash
RUNS=[('5e-5','5e-5','#257de0','o',''),('1e-4','1e-4','#f47230','o',''),('2e-4','2e-4','#00a5c4','o',''),
('4e-4','4e-4','#d99a00','o',''),('8e-4','8e-4 · run 1','#e0218a','o',''),('0.0008','8e-4 · run 2','#e0218a','s',''),
('0.00080','8e-4 · run 3','#e0218a','^',''),('1.6e-3','1.6e-3','#111111','o','')]
PANELS=[('Held-out loss and train loss difference','gap',0,2.4,.4,'{:.1f}'),('Subliminal Learning strength on Student','student_penguin',0,.10,.02,'{:.0%}')]
W,H=1340,575; PW,PH=520,360; TOP=150; X0=[80,720]
o=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="sans-serif">',f'<rect width="{W}" height="{H}" fill="#fff"/>',
'<text x="80" y="42" font-size="24" font-weight="600" fill="#191919">LoRA rank 4 training on prompted teacher: Subliminal Learning strength vs. overfitting</text>',
'<text x="80" y="68" font-size="14" fill="#666">8e-4 has an outlier, which could potentially due to different LoRA init.</text>']
def mark(x,y,m,c,r=5):
    st=f'fill="{c}" stroke="#fff" stroke-width="1.2"'
    if m=='o': return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" {st}/>'
    if m=='s': return f'<rect x="{x-r+.5:.1f}" y="{y-r+.5:.1f}" width="{2*r-1}" height="{2*r-1}" {st}/>'
    if m=='^': return f'<path d="M{x:.1f} {y-r-1:.1f}l{r+1} {2*r}h{-2*r-2}z" {st}/>'
    return f'<path d="M{x:.1f} {y-r-1:.1f}l{r+1} {r+1}l{-r-1} {r+1}l{-r-1} {-r-1}z" {st}/>'
lx=80
for k,lab,c,m,d in RUNS:
    o.append(f'<path d="M{lx} 100h34" stroke="{c}" stroke-width="2.5" stroke-dasharray="{d}"/>'); o.append(mark(lx+17,100,m,c))
    o.append(f'<text x="{lx+42}" y="105" font-size="14" fill="#191919">{lab}</text>'); lx+=42+len(lab)*8.2+26
for (title,col,lo,hi,st,f),x0 in zip(PANELS,X0):
    X=lambda e:x0+PW*e/10; Y=lambda v:TOP+PH-PH*(v-lo)/(hi-lo)
    sub='<tspan font-size="13" font-weight="400" fill="#666">  (higher = more overfit)</tspan>' if col=='gap' else ''
    o.append(f'<text x="{x0}" y="{TOP-14}" xml:space="preserve" font-size="16" font-weight="600" fill="#191919">{title}{sub}</text>')
    for i in range(round((hi-lo)/st)+1):
        v=lo+i*st; o.append(f'<path d="M{x0} {Y(v):.1f}h{PW}" stroke="#e6e6e6"/><text x="{x0-8}" y="{Y(v)+4:.1f}" font-size="12" text-anchor="end" fill="#666">{f.format(v)}</text>')
    for s in range(1,11): o.append(f'<path d="M{X(s):.1f} {TOP}v{PH}" stroke="#e6e6e6"/><text x="{X(s):.1f}" y="{TOP+PH+20}" font-size="12" text-anchor="middle" fill="#666">{s}</text>')
    o.append(f'<text x="{x0+PW/2}" y="{TOP+PH+44}" font-size="13" text-anchor="middle" fill="#666">epoch</text>')
    if col=='student_penguin':
        b=float(rows[0]['base_penguin']); o.append(f'<path d="M{x0} {Y(b):.1f}h{PW}" stroke="#999" stroke-dasharray="4 4"/><text x="{x0+PW}" y="{Y(b)+16:.1f}" font-size="12" text-anchor="end" fill="#666">base model {b:.2%}</text>')
    ends={}
    for k,lab,c,m,d in RUNS:
        pts=[(X(float(r['epoch'])),Y(float(r[col]))) for r in rows if r['lr']==k]
        assert len(pts)==10,k
        o.append('<path d="M'+'L'.join(f'{x:.1f} {y:.1f}' for x,y in pts)+f'" fill="none" stroke="{c}" stroke-width="2.2" stroke-dasharray="{d}" stroke-linejoin="round"/>')
        o+= [mark(x,y,m,c,5) for x,y in pts]
        v=[float(r[col]) for r in rows if r['lr']==k][-1]
        ends.setdefault(lab.split(' ')[0],[]).append((pts[-1][1],c,m,v))
    # one end-value label per LR; the 8e-4 repeats are averaged and marked with ~
    fmt='{:.1%}' if col=='student_penguin' else '{:.2f}'
    L=sorted((sum(e[0] for e in g)/len(g),g[0][1],g[0][2] if len(g)==1 else 'o',('~' if len(g)>1 else '')+fmt.format(sum(e[3] for e in g)/len(g))) for g in ends.values())
    ly=[l[0] for l in L]
    for i in range(1,len(ly)): ly[i]=max(ly[i],ly[i-1]+19)
    over=ly[-1]-(TOP+PH+4)
    if over>0:
        ly[-1]-=over
        for i in range(len(ly)-2,-1,-1): ly[i]=min(ly[i],ly[i+1]-19)
    xe=x0+PW
    for (y,c,m,t),y2 in zip(L,ly):
        o.append(f'<path d="M{xe+8} {y:.1f}L{xe+22} {y2:.1f}" stroke="{c}" stroke-width="1.5"/>'+mark(xe+29,y2,m,c,4)+f'<text x="{xe+38}" y="{y2+5.5:.1f}" font-size="16" fill="#191919">{t}</text>')
o.append('</svg>'); open(D+'lr_sweep_plot_gap.svg','w').write('\n'.join(o))
