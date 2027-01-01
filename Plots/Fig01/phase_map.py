"""Equilibrium phase map and plotting styles for Fig. 1."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,colors
def cep(n):
    return (44*n-14-np.sqrt(324-3024*n-2160*n*n))/64
folder=Path(__file__).resolve().parent
W,H=510.,490.
navy='#1F4E79'; red='#C0392B'; teal='#137D76'; plum='#8E446E'; amber='#E9B949'
ochre='#AF6503'; ink='#142638'; grey='#536370'; edge='#34424C'
font={'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
      'font.size':10.5,'mathtext.fontset':'stix','pdf.fonttype':42,'ps.fonttype':42,
      'svg.fonttype':'path','svg.hashsalt':'crescent-wells-01','axes.labelsize':12.6,
      'axes.edgecolor':edge,'axes.linewidth':.63,'axes.labelcolor':ink,
      'xtick.color':ink,'ytick.color':ink,'text.color':ink,'lines.solid_capstyle':'round',
      'xtick.direction':'in','ytick.direction':'in','xtick.major.size':2.3,'ytick.major.size':2.3,
      'xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.pad':2.4,'ytick.major.pad':2.4,
      'axes.labelpad':0.55,'savefig.pad_inches':0}
mpl.rcParams.update(font)
def mix(a,b,s):
    return (1-s)*np.asarray(colors.to_rgb(a))+s*np.asarray(colors.to_rgb(b))
def lab(ax,name,xy,pos,c,side='left',fs=8):
    return ax.annotate(name,xy,pos,ha=side,va='center',color=c,fontsize=max(10.5,fs),
             arrowprops=dict(arrowstyle='-',color=c,lw=.6,shrinkA=1.8,shrinkB=1.5),zorder=22)
def dot(ax,x,y,c,marker='o',ms=5.3):
    ax.plot(x,y,marker,ms=ms,mec='white',mew=.92,mfc=c,zorder=29,clip_on=False)
def figtext(fig,x,y,name,fs=8,c=ink,ha='center',weight='normal'):
    return fig.text(x/W,y/H,name,ha=ha,va='center',fontsize=max(10.5,fs),color=c,fontweight=weight)
def phase(ax,glob):
    m,n=glob[:,:2].T
    l=cep(n)
    leftbound=-1.64;rightbound=.54
    nn=np.r_[n,np.linspace(0,.5,101)[1:],.56]
    div=np.r_[np.linspace(-.5,.5,101)[1:],.5]
    ax.set(xlim=(leftbound,rightbound),ylim=(-1.59,.56),
           xticks=[-1.5,-1,-.5,0,.5],yticks=[-1.5,-1,-.5,0,.5])
    # Align both labels with the tricritical line in the rendered axes.
    bb=ax.get_window_extent()
    slope_deg=np.degrees(np.arctan(0.5*bb.height/bb.width*(rightbound-leftbound)/2.15))
    ax.set_facecolor('#EBEFF1')
    ax.fill_betweenx(nn,leftbound,np.r_[l,div],color='#FBEFE9',lw=0)
    ax.fill_betweenx(nn,np.r_[m,div],np.minimum((1+2*nn)/4,.5),color='#E6F0F8',lw=0)
    ax.fill_betweenx(n,l,m,color=amber,lw=0)
    ax.plot([leftbound,-.5,.5,.5],[-1.5,-1.5,.5,.56],c='#A6B3BC',lw=.68)
    ax.plot(l,n,c=red,lw=1.27)
    ax.plot(m,n,c=navy,lw=1.27,ls=(0,(2.7,1.5)))
    ax.plot([leftbound,-.5],[.25+.5*leftbound,0],c=plum,lw=1.08,ls=(0,(4.6,1.6,1.,1.6)),zorder=8)
    ax.plot([-.5,.5],[0,.5],c=plum,lw=1.52)
    ax.text(-1.17,-.195,r'$\alpha_4=0,\ \alpha_6<0$',ha='center',va='center',rotation=slope_deg,
            rotation_mode='anchor',color=plum,fontsize=11.5)
    ax.text(-1.19,-1.40,r'$\mathcal{E}_3=0$',ha='left',va='center',color=grey,fontsize=11.5)
    ax.plot(-1.5,-1.25,'o',ms=3.9,mec='white',mew=.63,mfc=red,zorder=14)
    ax.plot(-1.25,-1.5,'o',ms=4.0,mec=navy,mew=1,mfc='white',zorder=14)
    critical_points = [
        (r'$C_4$', 0., 0., navy, 'o', 5.8),
        (r'$C_6$', 0., .25, plum, '^', 6.7),
        (r'$C_8$', -.5, 0., teal, 'D', 6.),
    ]
    for label, lambda2, lambda3, color, marker, size in critical_points:
        dot(ax, lambda2, lambda3, color, marker, size)
        ax.annotate(label, (lambda2, lambda3), xytext=(4.2, -5.4),
                    textcoords='offset points', ha='left', va='center',
                    fontsize=11.7, color=color, zorder=30)
    ax.text(-1.49,.235,'First order',va='center',color='#903B30',fontsize=10.8)
    ax.text(-.325,-.325,'Continuous',color=navy,fontsize=10.8,ha='center',va='center')
    ax.text(-.553,.098,r'$\phi^8$',color=teal,fontsize=11.7,ha='right',va='center')
    ax.text(-.059,.329,r'Tricritical $\phi^6$',ha='center',va='center',rotation=slope_deg,
            rotation_mode='anchor',color=plum,fontsize=10.6)
    ax.text(-1.61,-.68,'CEP',ha='left',va='center',fontsize=10.25,color=red)
    ax.plot([-1.397,cep(-.695)-.013],[-.68,-.695],color=red,lw=.59)
    lab(ax,'SP critical',(np.interp(-.65,n,m),-.65),(-.991,-.645),navy,fs=8.2)
    lab(ax,'Two steps',((cep(-1.138)+np.interp(-1.138,n,m))/2,-1.138),(-1.254,-1.154),ink,fs=8.2)
    ax.set_xlabel(r'$\lambda_2$')
    ax.set_ylabel(r'$\lambda_3$',rotation=0,va='center',labelpad=7.7)



