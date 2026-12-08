import sys; sys.path.insert(0,'/home/claude')
import numpy as np, cv2, csv
from cadcheck.dataio import load_scene
from cadcheck import registration as R, observability as O
from cadcheck.cues import ImageFeatures, compute, CUES
GT={'T1':{10,24},'T2':{10},'T3':{25}}
TESTS=[('REF','BG_00.png'),('T1','BG_00_TestImage.png'),('T2','BG_00_TestImage2.png'),('T3','BG_00_TestImage3.png')]
sc=load_scene('data/case1/FG_00.png','data/case1/Mask_00_00.bmp','data/case1/0000.json')
rows=[]
for tag,f in TESTS:
    real=cv2.imread('data/case1/'+f)
    reg=R.register(sc.cad,real,(sc.mask>0).astype(np.uint8))
    lab=R.warp_labels(sc.mask,reg,real.shape)
    regions=O.analyse(lab,[p.stencil for p in sc.parts])
    F=ImageFeatures(real)
    for p in sc.parts:
        rg=regions[p.stencil]
        if not rg.testable: continue
        c=compute(F,rg.component,lab,p.stencil)
        rows.append(dict(img=tag,sv=p.stencil,name=p.name,cls=p.part_class,
            truth='ABSENT' if p.stencil in GT.get(tag,set()) else 'PRESENT',
            area=rg.main_px, **{k:c[k] for k in CUES}))
with open('out/cues.csv','w',newline='') as fh:
    w=csv.DictWriter(fh,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
import numpy as np
print(f"{'cue':<16}{'AUC':>7}{'presMin':>9}{'presP5':>9}{'absMax':>9}{'absMed':>9}")
A=[r for r in rows if r['truth']=='ABSENT']; P=[r for r in rows if r['truth']=='PRESENT']
Pn=[r for r in P if r['sv']!=2]
for c in CUES:
    a=np.array([r[c] for r in A],float); p=np.array([r[c] for r in Pn],float)
    a=a[np.isfinite(a)]; p=p[np.isfinite(p)]
    auc=np.mean([(pi>ai)+0.5*(pi==ai) for pi in p for ai in a])
    print(f"{c:<16}{auc:>7.3f}{p.min():>9.3f}{np.percentile(p,5):>9.3f}{a.max():>9.3f}{np.median(a):>9.3f}")
print("\nABSENT rows:")
for r in A: print('  ',r['img'],r['sv'],'  '+'  '.join(f"{c[:6]}={r[c]:.3f}" for c in CUES))
print("\nweakest PRESENT rows (by rel_texture):")
for r in sorted(Pn,key=lambda r:r['rel_texture'])[:6]:
    print('  ',r['img'],r['sv'],'  '+'  '.join(f"{c[:6]}={r[c]:.3f}" for c in CUES))
print("\nbox rows:")
for r in [r for r in P if r['sv']==2]: print('  ',r['img'],'  '+'  '.join(f"{c[:6]}={r[c]:.3f}" for c in CUES))
