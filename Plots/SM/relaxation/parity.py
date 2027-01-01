"""Fig. S1. Adapted from SM/v294/figures.py. Energies already use spin |0> as zero.
N=144 is plotted, N=112 tests convergence. All 161 grid points per curve.
"""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
import numpy as np
OUT=Path(__file__).resolve().parent
font_name = 'Times New Roman' if Path(findfont('Times New Roman')).stem.lower().startswith('times') else 'STIXGeneral'
BLUE, ORANGE, INK = '#176695', '#C6531B', '#202A33'
mpl.rcParams.update({'font.family':font_name,'pdf.fonttype':42,'ps.fonttype':42,
    'font.size':8.6,'axes.labelsize':9.4,'mathtext.fontset':'stix','axes.spines.top':False,
    'axes.spines.right':False,'axes.linewidth':.65,'xtick.major.size':3,'ytick.major.size':3,
    'lines.linewidth':1.35,'axes.edgecolor':INK,'text.color':INK,'axes.labelcolor':INK})
raw=np.genfromtxt(OUT.parents[2]/'SM'/'Closed'/'data'/'parity.csv',names=True,delimiter=',')
data=raw[raw['N']==144]
opt,=data[data['optimized']==1]
rows=data[data['optimized']==0]
grid=rows['gamma']; GC=opt['gamma_c']; gstar=opt['gamma']; minimum=opt['gap_minus']
assert len(raw)==324 and len(grid)==161 and np.all(np.diff(grid)>0)
gap=rows['gap_minus']
fig,(ax,bx)=plt.subplots(1,2,figsize=(.82*508.14/72,2.24))
fig.subplots_adjust(left=.105,right=.98,bottom=.215,top=.85,wspace=.39)
for panel,letter in zip((ax,bx),'ab'):
    panel.text(-.22,1.065,letter,weight='bold',fontsize=10,transform=panel.transAxes)
    panel.set(xlim=(grid[0],grid[-1]),xticks=[.632,.633,.634,.635],xlabel=r'$\gamma$')
    panel.axvline(GC,ymin=.31 if panel is ax else 0,color='#747C82',lw=.8,ls=':')
    panel.axvline(gstar,ymin=0 if panel is ax else (minimum-.04)/.12,color='#747C82',lw=.8,ls='--')
    for g,label in [(GC,r'$\gamma_c$'),(gstar,r'$\gamma_{\rm ac}$')]:
        panel.text(g,1.04,label,ha='center',transform=panel.get_xaxis_transform())
for j,key in enumerate(['E0_minus','E1_minus','E0_plus','E1_plus']):
    ax.plot(grid,rows[key],'-' if j<2 else '--',color=BLUE if j<2 else ORANGE,
            label={0:r'$\Pi=-1$',2:r'$\Pi=+1$'}.get(j))
ax.set_ylabel(r'$E/\omega_c$')
ax.legend(loc='lower left',frameon=False,fontsize=8.4)
bx.plot(grid,gap,color=BLUE)
bx.scatter(gstar,minimum,s=24,color=ORANGE,zorder=3)
bx.text(gstar,minimum-.009,r'$\Delta_{\rm ac}/\omega_c$',ha='center',va='top')
bx.set(ylabel=r'$(E_{1,-}-E_{0,-})/\omega_c$',ylim=(.04,.16))
fig.savefig(OUT/'parity.pdf',metadata={'CreationDate':None})
plt.close(fig)
