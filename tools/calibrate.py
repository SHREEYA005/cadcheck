import sys; sys.path.insert(0, '/home/claude')
import numpy as np, cv2
from cadcheck.dataio import load_scene
from cadcheck.pipeline import inspect

GT = {'T1': {10, 24}, 'T2': {10}, 'T3': {25}}
TESTS = [('REF','BG_00.png'),('T1','BG_00_TestImage.png'),
         ('T2','BG_00_TestImage2.png'),('T3','BG_00_TestImage3.png')]
sc = load_scene('data/case1/FG_00.png','data/case1/Mask_00_00.bmp','data/case1/0000.json')
rows=[]
for tag,f in TESTS:
    print(f"\n=== {tag} ===")
    r = inspect(sc, cv2.imread('data/case1/'+f), tag)
    for v in r.verdicts:
        if v.status=='NOT_OBSERVABLE': continue
        truth = 'ABSENT' if v.stencil in GT.get(tag,set()) else 'PRESENT'
        rows.append((tag,v.stencil,v.name,truth,v.status,v.confidence,
                     v.abs_evidence,v.rel_evidence,v.power))
print("\n\n%-4s %-4s %-32s %-8s %-10s %6s %6s %7s"%('img','SV','name','truth','pred','conf','abs','rel'))
err=0
for t,sv,nm,truth,pred,conf,a,rl,pw in rows:
    bad = (pred!=truth)
    err += bad
    print(f"{t:<4} {sv:<4} {nm[:30]:<32} {truth:<8} {pred:<10} {conf:6.3f} {a:6.3f} {rl:7.3f}{'   <-- MISMATCH' if bad else ''}")
pres=[c for *_,truth,pred,c,a,rl,pw in [(r) for r in rows] if truth=='PRESENT']
absn=[c for *_,truth,pred,c,a,rl,pw in [(r) for r in rows] if truth=='ABSENT']
P=[r[5] for r in rows if r[3]=='PRESENT']; A=[r[5] for r in rows if r[3]=='ABSENT']
print(f"\nconfidence  PRESENT: min={min(P):.3f} med={np.median(P):.3f}")
print(f"confidence  ABSENT : max={max(A):.3f} med={np.median(A):.3f}")
print(f"separation margin = {min(P)-max(A):+.3f}   mismatches={err}/{len(rows)}")
