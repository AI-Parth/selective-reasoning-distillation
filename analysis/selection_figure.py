import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
r,p=[json.loads(Path('results/'+n+'.json').read_text()) for n in ('routing','paired')]
fig,axes=plt.subplots(1,2,figsize=(8,2.65),layout='constrained')
for ax,title in zip(axes,['A    Choosing one of four forks','B    Training on error windows']):
    ax.set_title(title,loc='left',fontweight='bold',fontsize=11,pad=11)
    ax.spines[['left','top','right']].set_visible(False)
    ax.grid(axis='y',color='#e0e6ed',lw=.7)
    ax.tick_params(length=0,labelsize=9,pad=5)
    ax.axhline(0,color='#718396',lw=1)
def mark(ax,i,y,ci,col):
    ax.errorbar(i,y,[[y-ci[0]],[ci[1]-y]],color=col,fmt='o',capsize=4,lw=1.6,zorder=3)
for i,k in enumerate(['0','4','8','16','32']):
    mark(axes[0],i,100*r[k]['gain'],[100*x for x in r[k]['ci']],'#087770')
axes[0].set(xticks=range(5),xticklabels=['0','4','8','16','32'],ylim=(-3,7),xlim=(-.55,4.55),xlabel='Tokens after substitution',ylabel='Repair gain (pp)')
for i,k in enumerate(['short','long']):
    for j,(ds,c) in enumerate(zip(p,['#173f71','#b6571e'])):
        v=p[ds][k]
        mark(axes[1],i+.16*j-.08,v['pp'],v['ci'],c)
        if i==0: axes[1].plot([],[],color=c,marker='o',ls='',label=['GSM8K','MATH L1–3'][j])
axes[1].set(xticks=[0,1],xticklabels=['32','256'],ylim=(-11,10),xlim=(-.56,1.56),xlabel='Window width (tokens)',ylabel='Accuracy gain (pp)')
axes[1].legend(frameon=False,ncol=2,loc='upper left',fontsize=8,handletextpad=.2,columnspacing=1)
fig.savefig('paper/figs/selection.pdf')
fig.savefig('paper/figs/selection.png',dpi=130)
