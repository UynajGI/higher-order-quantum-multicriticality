"""S2. Projected populations at two rates, then approach to the analytic amplitude.
All eight selected projections and all ten A/B rows are displayed without fitting.
"""
from pathlib import Path
from math import gamma
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, ticker
from matplotlib.font_manager import findfont
import numpy as np
OUT=Path(__file__).resolve().parent
font_name = 'Times New Roman' if Path(findfont('Times New Roman')).stem.lower().startswith('times') else 'STIXGeneral'
mpl.rcParams.update({'font.family':font_name,'mathtext.fontset':'stix',
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','font.size':8.2,
    'axes.spines.right':False,'axes.spines.top':False,'axes.labelsize':9.4,
    'axes.linewidth':.7,'lines.linewidth':1.2,'legend.fontsize':8.2,'legend.frameon':False,
    'xtick.major.size':3,'ytick.major.size':3,'xtick.major.pad':2,'ytick.major.pad':2})
fig,(a,b,c)=plt.subplots(1,3,figsize=(.88*508.14/72,2.11))
fig.subplots_adjust(left=.093,right=.984,bottom=.225,top=.845,wspace=.57)
for ax,tag in zip((a,b,c),'abc'):
    ax.text(-.31,1.077,tag,transform=ax.transAxes,weight='bold',fontsize=10)
raw=np.genfromtxt(OUT.parents[2]/'SM'/'Dissipation'/'data'/'selected.csv',delimiter=',',names=True)
checks=np.genfromtxt(OUT.parents[2]/'SM'/'Dissipation'/'data'/'all.csv',delimiter=',',names=True)
assert len(raw)==8 and len(checks)>=16
floor=.0003
for k,(rate,color) in enumerate(zip([0,.05],['#B34919','#126591'])):
    r=np.sort(raw[raw['rate']==rate],order='eta'); eta=r['eta']
    assert np.array_equal(eta,[128,256,512,1024]) and np.all(eta>0)
    w=np.array([r['w'+str(i)] for i in range(4)])
    np.testing.assert_allclose(w.sum(0),1,atol=1e-11,rtol=0)
    assert np.all(w>0) and np.all(w<1)
    assert np.min(w[:,1])>floor
    a.bar(np.arange(4)+(k-.5)*.39,w[:,1]-floor,.38,bottom=floor,color=color,label=f'{rate:g}',hatch=['','///'][k],edgecolor='white',lw=.25)
    b.plot(eta,1-w[0],['o-','s--'][k],color=color,ms=3.1,mew=.5)
    for row in r:
        controls=checks[(checks['eta']==row['eta'])&(checks['rate']==rate)&(checks['N']!=row['N'])]
        assert len(controls) and np.all((controls['excited']>.0007)&(controls['excited']<1.2))
        b.plot(controls['eta'],controls['excited'],['o','s'][k],color=color,mfc='none',ms=6.1,mew=.68,ls='none')
a.set(yscale='log',ylim=(floor,2.2),xticks=range(4),xlabel='$j$',ylabel='$w_j$')
a.text(.055,1.085,r'$d_{\rm col}$',transform=a.transAxes)
a.legend(loc='center left',bbox_to_anchor=(.23,1.116),ncol=2,borderaxespad=0,handlelength=1.25,handletextpad=.38,columnspacing=.9)
b.set(xscale='log',yscale='log',xlim=(106,1250),ylim=(.0007,1.2),ylabel=r'$1-w_0$',xlabel=r'$\eta$')
b.set_xticks(eta,labels=['128','256','512','1024'])
b.xaxis.set_minor_locator(ticker.NullLocator())
for panel in [a,b]:
    panel.set_yticks([.001,.01,.1,1]); panel.yaxis.set_minor_locator(ticker.LogLocator(subs=(2,5)))
x=np.array([165.,780.]); b.plot(x,10/x,':',lw=1.25,color='#474747')
b.text(390,.05,r'$\eta^{-1}$',color='#343434')
large=np.genfromtxt(OUT.parents[2]/'SM'/'Dissipation'/'data'/'octic_large_eta.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
assert len(large)==10 and np.all(large['rate']==.05)
for k,seq in enumerate('AB'):
    r=np.sort(large[large['sequence']==seq],order='eta'); e=r['eta'].astype(float)
    assert np.array_equal(e,[512,1024,2048,4096,8192])
    c.plot(e**(-.25),r['n']/e**.75,['o-','+--'][k],ms=[6,5][k],mfc='white',mew=1,lw=[1.45,.85][k],color=['#126591','#242424'][k],label=seq)
limit=(45/4)**.25*gamma(3/8)/gamma(1/8)
c.axhline(limit,color='#555555',ls=':',lw=1.15)
c.text(.009,limit+.0016,f'{limit:.5f}',color='#343434')
c.set(xlim=(0,.229),ylim=(.572,.637),xticks=[0,.05,.1,.15,.2],yticks=[.58,.60,.62],xlabel=r'$\eta^{-1/4}$',ylabel=r'$n_{\rm ss}/\eta^{3/4}$')
c.legend(loc='upper left',handlelength=1.9,borderaxespad=.24,labelspacing=.28)
fig.savefig(OUT/'confinement.pdf',metadata={'CreationDate':None})
plt.close(fig)
