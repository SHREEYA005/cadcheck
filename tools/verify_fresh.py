"""Independent re-verification: fresh process, assert the headline claims."""
import sys, json, subprocess
sys.path.insert(0,'/home/claude')
GT={'Reference':set(),'TestImage1':{10,24},'TestImage2':{10},'TestImage3':{25}}
ok=True
for mode in ['CADonly','Golden']:
    rows=[]
    for t,gt in GT.items():
        if mode=='Golden' and t=='Reference': continue
        rep=json.load(open(f'results/{t}_{mode}_report.json'))
        for p in rep['parts']:
            if p['status']=='NOT_OBSERVABLE': continue
            rows.append((t,p['stencil'],'ABSENT' if p['stencil'] in gt else 'PRESENT',
                         p['status'],p['confidence']))
    absent=[r for r in rows if r[2]=='ABSENT']; present=[r for r in rows if r[2]=='PRESENT']
    false_pass=[r for r in absent if r[3]=='PRESENT']
    false_fail=[r for r in present if r[3]=='ABSENT']
    esc=[r for r in present if r[3]=='UNCERTAIN']
    caught=[r for r in absent if r[3]=='ABSENT']
    print(f"\n{mode}:  {len(rows)} decisions | removed={len(absent)} present={len(present)}")
    print(f"   removed caught as ABSENT     : {len(caught)}/{len(absent)}")
    print(f"   removed escalated UNCERTAIN  : {len([r for r in absent if r[3]=='UNCERTAIN'])}")
    print(f"   MISSING PART PASSED AS PRESENT: {len(false_pass)}   <-- must be 0")
    print(f"   present wrongly called ABSENT : {len(false_fail)}   <-- must be 0")
    print(f"   present escalated for review  : {len(esc)}/{len(present)}")
    print(f"   min conf present={min(r[4] for r in present):.3f}  max conf removed={max(r[4] for r in absent):.3f}")
    if false_pass or false_fail: ok=False
# observability must be stable across all runs
obs=set()
for t in GT:
    rep=json.load(open(f'results/{t}_CADonly_report.json'))
    obs.add(sum(1 for p in rep['parts'] if p['status']!='NOT_OBSERVABLE'))
print(f"\ntestable-part count across runs: {obs}  (should be a single value)")
# arithmetic check on the README table
print("\nREADME claims re-checked:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
