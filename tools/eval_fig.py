import sys; sys.path.insert(0,'/home/claude')
import json, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

GT={'TestImage1':{10,24},'TestImage2':{10},'TestImage3':{25},'Reference':set()}
INK='#1c1a18'; MUT='#6b7280'; PAPER='#faf9f7'
C={'PRESENT':'#16a34a','ABSENT':'#dc2626','UNCERTAIN':'#f59e0b','NOT_OBSERVABLE':'#9ca3af'}

def load(tag,mode):
    return json.load(open(f'results/{tag}_{mode}_report.json'))

fig=plt.figure(figsize=(17,9.6)); fig.patch.set_facecolor(PAPER)
gs=fig.add_gridspec(2,2,height_ratios=[1.35,1],hspace=0.42,wspace=0.18,
                    left=0.055,right=0.985,top=0.835,bottom=0.075)

# --- panel 1: per-part confidence, Mode A, all four images
ax=fig.add_subplot(gs[0,:]); ax.set_facecolor(PAPER)
tags=['Reference','TestImage1','TestImage2','TestImage3']
reps={t:load(t,'CADonly') for t in tags}
names=[p['name'] for p in reps['Reference']['parts'] if p['status']!='NOT_OBSERVABLE']
short=[n if len(n)<22 else 'hexnut ...'+n[-6:] for n in names]
x=np.arange(len(names)); w=0.2
for i,t in enumerate(tags):
    m={p['name']:p for p in reps[t]['parts']}
    vals=[m[n]['confidence'] or 0 for n in names]
    cols=[C[m[n]['status']] for n in names]
    bars=ax.bar(x+(i-1.5)*w, vals, w, color=cols, edgecolor='white', linewidth=0.6)
    for j,n in enumerate(names):
        if m[n]['stencil'] in GT[t]:
            ax.scatter(x[j]+(i-1.5)*w, vals[j]+0.035, marker='v', s=46, color='#111827', zorder=5)
ax.axhline(0.58,color='#16a34a',ls='--',lw=1.4); ax.axhline(0.40,color='#dc2626',ls='--',lw=1.4)
ax.text(0.0,0.608,'PRESENT threshold',fontsize=9,color='#16a34a',ha='left',bbox=dict(fc=PAPER,ec='none',pad=1.2))
ax.text(0.0,0.345,'ABSENT threshold',fontsize=9,color='#dc2626',ha='left',bbox=dict(fc=PAPER,ec='none',pad=1.2))
ax.set_xticks(x); ax.set_xticklabels(short,rotation=28,ha='right',fontsize=9.5,color=INK)
ax.set_ylabel('presence confidence',fontsize=11,color=INK); ax.set_ylim(0,1.02)
ax.set_title('Mode A — CAD-only.  Four bars per part: Reference, TestImage1, TestImage2, TestImage3.   ▼ marks a genuinely removed part',
             fontsize=12.5,color=INK,loc='left',pad=26)
for s_ in ('top','right'): ax.spines[s_].set_visible(False)
ax.spines['left'].set_color('#d6d3d1'); ax.spines['bottom'].set_color('#d6d3d1')
ax.grid(axis='y',color='#e7e5e4',lw=0.8); ax.set_axisbelow(True)
ax.legend(handles=[Patch(facecolor=C[k],label=k.replace('_',' ').title()) for k in
                   ['PRESENT','UNCERTAIN','ABSENT']],loc='lower left',ncol=3,fontsize=9.5,
          frameon=False,bbox_to_anchor=(0.52,1.005))

# --- panel 2: separation
ax2=fig.add_subplot(gs[1,0]); ax2.set_facecolor(PAPER)
for mi,(mode,lbl) in enumerate([('CADonly','Mode A  CAD only'),('Golden','Mode B  + golden ref')]):
    P,A=[],[]
    for t in tags:
        if mode=='Golden' and t=='Reference': continue
        for p in load(t,mode)['parts']:
            if p['status']=='NOT_OBSERVABLE': continue
            (A if p['stencil'] in GT[t] else P).append(p['confidence'])
    ax2.scatter(P,np.full(len(P),mi)+np.random.RandomState(0).normal(0,.055,len(P)),
                s=30,color='#16a34a',alpha=.65,label='present (truth)' if mi==0 else None)
    ax2.scatter(A,np.full(len(A),mi)+np.random.RandomState(1).normal(0,.045,len(A)),
                s=86,color='#dc2626',marker='X',label='removed (truth)' if mi==0 else None,zorder=4)
    ax2.text(1.02,mi,f'  min(present)={min(P):.2f}\n  max(removed)={max(A):.2f}',
             fontsize=9.5,va='center',color=MUT)
ax2.set_yticks([0,1]); ax2.set_yticklabels(['Mode A\nCAD only','Mode B\n+ golden ref'],fontsize=10.5,color=INK)
ax2.set_xlim(-0.03,1.38); ax2.set_ylim(-0.6,1.6); ax2.set_xlabel('confidence',fontsize=11,color=INK)
ax2.set_title('Separation between present and removed parts',fontsize=12.5,color=INK,loc='left',pad=10)
ax2.axvspan(0,0.40,color='#fee2e2',alpha=.5); ax2.axvspan(0.40,0.58,color='#fef3c7',alpha=.5)
ax2.axvspan(0.58,1.0,color='#dcfce7',alpha=.5)
for s_ in ('top','right'): ax2.spines[s_].set_visible(False)
ax2.spines['left'].set_color('#d6d3d1'); ax2.spines['bottom'].set_color('#d6d3d1')
ax2.legend(fontsize=9.5,frameon=False,loc='lower right')

# --- panel 3: observability
ax3=fig.add_subplot(gs[1,1]); ax3.set_facecolor(PAPER)
rep=reps['Reference']
from collections import Counter
obs=Counter(p['observability'] for p in rep['parts'])
order=['OBSERVABLE','MARGINAL','OCCLUDED','NOT_IN_VIEW']
cols=['#0f766e','#5eead4','#fcd34d','#d4d4d8']
vals=[obs.get(k,0) for k in order]
b=ax3.barh(range(4),vals,color=cols,height=.62)
for i,v in enumerate(vals):
    ax3.text(v+0.35,i,str(v),va='center',fontsize=11,color=INK,fontweight='bold')
ax3.set_yticks(range(4)); ax3.set_yticklabels(
    ['Observable\nlarge coherent region','Marginal\nsmall but coherent',
     'Occluded\nanti-aliasing slivers only','Not in view\nzero stencil pixels'],fontsize=9.5,color=INK)
ax3.invert_yaxis(); ax3.set_xlim(0,24); ax3.set_xlabel('parts (of 32 in the catalogue)',fontsize=11,color=INK)
ax3.set_title('Observability gate — what this single view can honestly judge',fontsize=12.5,color=INK,loc='left',pad=10)
for s_ in ('top','right'): ax3.spines[s_].set_visible(False)
ax3.spines['left'].set_color('#d6d3d1'); ax3.spines['bottom'].set_color('#d6d3d1')
ax3.grid(axis='x',color='#e7e5e4',lw=0.8); ax3.set_axisbelow(True)

fig.text(0.055,0.955,'CADCheck — evaluation on the supplied test set',fontsize=22,fontweight='bold',color=INK)
fig.text(0.055,0.930,'4 photographs x 14 testable parts = 56 part-level decisions.  Ground truth: TestImage1 removes a nut and its washer, '
                     'TestImage2 removes a washer only, TestImage3 removes a nut only.',fontsize=11.5,color=MUT)
fig.savefig('docs/evaluation.png',dpi=132,facecolor=PAPER)
print('saved')
