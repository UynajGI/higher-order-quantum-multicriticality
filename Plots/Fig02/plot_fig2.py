"""Redraw Fig. 2 from the five Fig. 2 QuTiP CSVs with Python 3.
Requires NumPy, Matplotlib (Times New Roman and STIX), and PyMuPDF.
The displayed exponents and uncertainties are the author's original annotations.
Panel (d) uses the CSV tau coordinate, labeled mu_B in the final figure.
"""
from pathlib import Path
import pymupdf
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, FixedLocator, NullFormatter

HERE=Path(__file__).resolve().parent

INK='#26343D'

ETAS=2**np.arange(8,17,2)
COLOR=['#4E79A7','#F28E2B','#E15759','#76B7B2','#59A14F']
MARK=['o','s','D','^','v']
CLASS=['#2F5F7F','#B17A9A','#4C8777']
STYLE=['-',(0,(3.2,1.2)),(0,(4,1,1,1))]


def load(name):return np.genfromtxt(HERE.parents[1]/'Main'/'Fig02'/'data'/(name+'.csv'),names=True,delimiter=',')

def marks(ax,x,y,i,ms=3.35,z=3,edge=.62):
    # Hollow symbols preserve overlap order while keeping the eta encoding visible.
    ax.plot(x,y,ls='none',marker=MARK[i],ms=ms,mfc='none',mec=COLOR[i],mew=edge,zorder=z)

def scaling(ax):
    a=load('a_threshold'); small=load('a_inset')
    ax.set(xscale='log',yscale='log',xlim=(175,2.55e5),ylim=(1.,2100),xlabel=r'$\eta$',ylabel=r'$\langle\hat a^\dagger\hat a\rangle$')
    ax.set_xticks(ETAS[::2],[r'$2^8$',r'$2^{12}$',r'$2^{16}$']); ax.set_yticks([1,10,100,1000])
    ax.xaxis.set_minor_locator(FixedLocator(ETAS[1::2]));ax.xaxis.set_minor_formatter(NullFormatter());ax.yaxis.set_minor_locator(NullLocator())
    sub=ax.inset_axes([.16,.693,.395,.301]);sub.set(xscale='log',yscale='log',xlim=(7e-5,.075),ylim=(1.5e-4,3.4))
    sub.set_xticks([.001],['10⁻³']);sub.set_yticks([.01],['10⁻²']);sub.tick_params(labelsize=6.2,pad=.6,length=1.25,width=.42,direction='in')
    for spine in sub.spines.values():spine.set_visible(True);spine.set_linewidth(.43)
    for axis in (sub.xaxis,sub.yaxis):axis.set_minor_locator(NullLocator())
    sub.text(.036,.975,r'$n_\eta$',transform=sub.transAxes,ha='left',va='top',fontsize=5.4)
    sub.text(.95,.04,r'$\delta$',transform=sub.transAxes,ha='right',va='bottom',fontsize=7.2)
    for j,p in enumerate((4,6,8)):
        vals=a[a['order']==p]; subvals=small[small['order']==p];ex=(p-2)/(p+2)
        amp=np.exp(np.mean(np.log(vals['n'])-ex*np.log(ETAS)))
        xx=np.array([214.,8.5e4]);ax.plot(xx,amp*xx**ex,c=CLASS[j],ls=STYLE[j],lw=.94)
        for i,n in enumerate(vals['n']):marks(ax,ETAS[i],n,i,4.45,edge=.72)
        ax.text(9.2e4,amp*9.2e4**ex,('1/3','1/2','3/5')[j],ha='left',va='center',color=CLASS[j],fontsize=6.9)
        sub.plot(subvals['delta'],subvals['n_c'],color=CLASS[j],lw=.65,ls=STYLE[j])
        marks(sub,subvals['delta'],subvals['n_c'],4,2.25,edge=.62)
    ax.text(.98,.035,r'$\delta=0$',va='bottom',ha='right',transform=ax.transAxes,fontsize=6.8)

def rest(b,c,d):
    bc=load('bc');dd=load('d');theory=load('d_theory')
    for ax in [b,c]:ax.set(xlim=(.08,2.12),xticks=[.5,1.,1.5,2.],xlabel=r'$\zeta\eta^{y_\zeta}$')
    b.set(ylim=(.43,1.045),yticks=[.5,.7,.9,1.0],ylabel=r'$\eta^{y_\Delta}\Delta_{\rm ac}/\omega_c$')
    c.set(ylim=(.045,.165),yticks=[.05,.10,.15],ylabel=r'$\eta^{y_\gamma}\delta\gamma_*$')
    b.text(.045,.041,r'$y_\zeta=0.40\pm0.04$'+'\n'+r'$y_\Delta=0.59\pm0.03$',ha='left',va='bottom',transform=b.transAxes,fontsize=7.3)
    c.text(.966,.963,r'$y_\zeta=0.40\pm0.04$'+'\n'+r'$y_\gamma=1.19\pm0.03$',ha='right',va='top',transform=c.transAxes,fontsize=7.3)
    d.set(xlim=(-4.42,4.4),ylim=(.50,1.145),xticks=[-4,-2,0,2,4],yticks=[.6,.8,1.],ylabel=r'$F\Delta_{\rm s}/\omega_c$')
    # v267 centered μ_B by glyph advances with a 0.16 pt gap. Compensate
    # for MathText's rounded label width and its default subscript spacing.
    width_pt=d.get_position().width*d.figure.get_figwidth()*72
    d.set_xlabel(r'$\mu_{\hspace{0.022425}B}$',x=.5+.50844/width_pt)
    d.axvspan(-4.42,0,fc='#FCF5E4',ec='none',zorder=0)
    d.plot(theory['tau'],theory['product'],color=CLASS[0],lw=.61,zorder=8)
    d.annotate('0.9917',xy=(0,theory['product'][160]),xytext=(.74,1.072),fontsize=7.2,color=CLASS[0],arrowprops=dict(arrowstyle='-',lw=.55,color=CLASS[0],shrinkB=1.4),zorder=9)
    for i,e in enumerate(ETAS):
        v=bc[bc['eta']==e];w=dd[dd['eta']==e];x=v['zeta']*e**.4
        # Use the complete common X grid for every eta, matching the dense early layout.
        visible=np.arange(len(v))
        for ax,xx,yy in [(b,x[visible],v['gap'][visible]*e**.59),(c,x[visible],v['delta_kappa'][visible]*e**1.19)]:
            marks(ax,xx,yy,i,4.25,3+i)
        # The main panel shows the three requested high-frequency series only.
        if e in (4096,16384,65536):
            marks(d,w['tau'],w['product'],i,4.25,10+i)

def draw():
    mpl.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'mathtext.fontset':'stix','font.size':7.2,'pdf.fonttype':42,'svg.fonttype':'path','axes.linewidth':.65,'axes.edgecolor':INK,'text.color':INK,'xtick.color':INK,'ytick.color':INK,'axes.labelcolor':INK,'axes.labelsize':10.3,'axes.labelpad':.8,'axes.spines.top':False,'axes.spines.right':False,'lines.solid_capstyle':'round','path.simplify':False})
    fig,axs=plt.subplots(2,2,figsize=(246/72.27,90/25.4))
    fig.subplots_adjust(left=.133,right=.982,top=.817,bottom=.102,wspace=.43,hspace=.50)
    a,b,c,d=axs.flat;scaling(a);rest(b,c,d)
    for tag,ax in zip('abcd',axs.flat):
        ax.tick_params(which='both',length=2.25,width=.58,pad=1.35,labelsize=7.2)
        ax.text(0,1.044,f'({tag})',fontweight='bold',fontsize=8.1,ha='left',va='bottom',transform=ax.transAxes)
    freq=[Line2D([],[],ls='none',marker=mark,markersize=4.6,markerfacecolor='none',markeredgecolor=col,markeredgewidth=.75,label=rf'$\eta=2^{{{j}}}$') for col,mark,j in zip(COLOR,MARK,range(8,17,2))]
    orders=[Line2D([],[],ls=style,color=col,lw=1.,label=rf'$\phi^{j}$') for style,col,j in zip(STYLE,CLASS,[4,6,8])]
    for handles,y,gap,size in [(freq,.986,1.28,7.6),(orders,.927,2.05,7.8)]:
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.52,y),ncol=len(handles),borderaxespad=0,borderpad=.1,frameon=False,handlelength=1.65 if len(handles)==3 else .78,handletextpad=.36,columnspacing=gap,fontsize=size)
    fig.savefig(HERE/'Fig2.pdf')
    fig.savefig(HERE/'Fig2.svg')
    plt.close(fig)
    # Match the v267 review raster's exact page-to-pixel scaling.
    with pymupdf.open(HERE/'Fig2.pdf') as doc:
        page=doc[0]
        matrix=pymupdf.Matrix(1022/page.rect.width,1063/page.rect.height)
        page.get_pixmap(matrix=matrix).save(HERE/'Fig2.png')

if __name__=='__main__':draw()
