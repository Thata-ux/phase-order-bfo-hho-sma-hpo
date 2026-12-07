import json,glob,sys,numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
RES, P3U, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','Times New Roman'],'font.size':8,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':'#555','axes.labelcolor':'#222','xtick.color':'#444','ytick.color':'#444'})
BLUE,ORANGE='#257de0','#f47230'; HS={'ORD-BHS','ORD-HBS','ORD-HSB'}
d=json.load(open(f'{RES}/analysis/keputusan.json'))
mr=d['reeval_cv_wf1']['mean_rank']; cd=d['reeval_cv_wf1']['global_']['nemenyi_CD']
order=sorted(mr,key=mr.get)
fig,ax=plt.subplots(figsize=(3.4,1.9),dpi=300)
for i,o in enumerate(order):
    hs=o in HS; ax.scatter(mr[o],i,s=34,marker='o' if hs else 's',color=BLUE if hs else ORANGE,zorder=3,edgecolor='white',linewidth=1)
    ax.text(mr[o]+0.12,i,f"{o[4:]}  {mr[o]:.2f}",va='center',fontsize=7.5,color='#222')
best=mr[order[0]]; y=-1.0
ax.plot([best,best+cd],[y,y],color='#222',lw=1.2)
for xx in (best,best+cd): ax.plot([xx,xx],[y-0.18,y+0.18],color='#222',lw=1.2)
ax.text(best+cd/2,y-0.3,f'CD = {cd:.2f}',ha='center',va='bottom',fontsize=7)
ax.set_yticks([]); ax.spines['left'].set_visible(False); ax.set_xlim(1,6.3); ax.set_ylim(-2.0,len(order)-0.4); ax.invert_yaxis()
ax.set_xlabel('Mean rank of re-evaluated wF1 (1 = best)')
ax.legend(handles=[Line2D([],[],marker='o',ls='',color=BLUE,label='HHO before SMA'),Line2D([],[],marker='s',ls='',color=ORANGE,label='SMA before HHO')],
          loc='center right',fontsize=6.5,frameon=False,handletextpad=0.3)
ax.grid(axis='x',color='#e5e5e5',lw=0.5); ax.set_axisbelow(True)
fig.tight_layout(pad=0.2); fig.savefig(f'{OUT}/fig1_rank.png'); plt.close()

cur={}
for f in glob.glob(f'{RES}/units/*__order.json'):
    for a,v in json.load(open(f))['arms'].items(): cur.setdefault(a,[]).append(np.array(v['trace_best'][:270]))
for f in glob.glob(f'{P3U}/*__hyb2.json'):
    cur.setdefault('ORD-BHS',[]).append(np.array(json.load(open(f))['arms']['HYB-IR']['trace_best'][:270]))
style={'ORD-BHS':(BLUE,'-'),'ORD-HBS':(BLUE,'--'),'ORD-HSB':(BLUE,':'),'ORD-BSH':(ORANGE,'-'),'ORD-SBH':(ORANGE,'--'),'ORD-SHB':(ORANGE,':')}
fig,ax=plt.subplots(figsize=(3.4,2.2),dpi=300); x=np.arange(1,271); ends={}
for o,(c,ls) in style.items():
    A=np.vstack(cur[o]); g=np.median(A-A[:,[19]],axis=0)*100
    ax.plot(x[19:],g[19:],color=c,ls=ls,lw=1.3); ends[o]=g[-1]
last=-9
for o,yv in sorted(ends.items(),key=lambda t:t[1]):
    yy=max(yv,last+0.12); last=yy
    ax.plot([270,276],[yv,yy],color='#999',lw=0.4); ax.text(278,yy,o[4:],fontsize=6.5,va='center',color='#222')
ax.set_xlim(20,300); ax.set_xlabel('Search evaluations'); ax.set_ylabel('Median gain in best search\nCV wF1 (percentage points)')
ax.grid(color='#eeeeee',lw=0.5); ax.set_axisbelow(True)
ax.legend(handles=[Line2D([],[],color=BLUE,lw=1.3,label='HHO before SMA'),Line2D([],[],color=ORANGE,lw=1.3,label='SMA before HHO'),
   Line2D([],[],color='#555',ls='-',lw=1,label='BFO first'),Line2D([],[],color='#555',ls='--',lw=1,label='BFO middle'),Line2D([],[],color='#555',ls=':',lw=1,label='BFO last')],
   fontsize=6,frameon=False,loc='lower right')
fig.tight_layout(pad=0.2); fig.savefig(f'{OUT}/fig2_conv.png'); plt.close()
print('ok')
