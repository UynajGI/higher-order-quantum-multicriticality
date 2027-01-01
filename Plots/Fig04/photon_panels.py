"""Plot ground-state photon density on common scales."""
from phase_map import W,H,mix,ink,grey,teal,red,navy,ochre,np,plt
from itertools import groupby
from matplotlib.ticker import FormatStrFormatter

def draw_scans(fig,folder):
    scans=np.genfromtxt(folder/'apb_scans.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
    rows=np.genfromtxt(folder/'apb_events.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
    for i,(name,c,mkr,row,left,title) in enumerate(zip('APB',[red,ochre,navy],
            ['s','o','o'],rows,[.629,.613,.596],['A   Direct jump','P   Two steps','B   Continuous response'])):
        right=left+.008
        data=[[(p['kappa'],p['n_BO']) for p in branch] for _,branch in
              groupby(scans[scans['point']==name],key=lambda p:p['branch'])]
        kc,ks,s1,s2=(row[k] for k in ('kappa_c','kappa_event','n_left','n_right'))
        x0=[32,200,368][i]
        wid=136
        fig.text((x0+.5*wid)/W,134/H,title,ha='center',va='center',color=c,
                 fontsize=10.4,fontweight='bold')
        a=fig.add_axes([x0/W,29/H,wid/W,93/H])
        a.set_xlim(left,right);a.set_ylim(-.075,1.625)
        a.set_xticks(left+np.array([.001,.004,.007]))
        a.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        a.set_yticks([0,.5,1.,1.5],['0','0.5','1','1.5'])
        a.tick_params(labelsize=10.4,pad=2.0)
        if i==0:a.set_ylabel(r'$n_\eta$',fontsize=11.9,labelpad=.4)
        a.set_xlabel(r'$\gamma$',fontsize=12.3,labelpad=.2)
        for j,seg in enumerate(data):
            v=np.asarray(seg)
            if j:
                a.fill_between(v[:,0],0,v[:,1],facecolor=mix(c,'white',.914),lw=0,zorder=0)
            a.plot(*v.T,c=c,lw=1.57,zorder=6,clip_on=True)
        def txt(x,y,s,color=c,fs=8.15,ha='center'):
            a.text(x,y,s,fontsize=max(10.5,fs),color=color,ha=ha,va='center',zorder=12)
        def pt(x,y,marker=mkr,ms=4.85,clr=c):
            a.plot(x,y,marker,mfc=clr,mec='white',mew=.75,ms=ms,ls='none',zorder=11)
        if i in [0,1]:
            a.plot([ks,ks],[s1,s2],c=c,ls=(0,(2.45,1.9)),lw=1.03,zorder=5)
            pt(ks,s1);pt(ks,s2)
        if i>0:
            pt(kc,0,marker='o',ms=4.0,clr=ink)
        txt(.5*(left+kc),.165,'NP',ink)
        if i==0:
            txt(.5*(ks+right),.89,'SP')
            txt(ks-.00035,.655,r'$\Delta n_\eta$',c,9.3,'right')
        elif i==1:
            txt(.5*(kc+ks),.30,r'$\mathrm{SP}_1$',c,9.3)
            txt(.5*(ks+right),.695,r'$\mathrm{SP}_2$',c,9.3)
            a.plot([kc,kc],[.054,.654],color=grey,lw=.47,ls=(0,(2.2,2)),zorder=3)
            a.annotate('',xy=(ks,.575),xytext=(kc,.575),
                       arrowprops=dict(arrowstyle='<->',color=ink,lw=.64,shrinkA=.5,shrinkB=.5,mutation_scale=7))
            txt(.5*(kc+ks),.738,r'$\Delta\gamma$',ink,9.2)
        else:
            pt(ks,s2,ms=5.2)
            a.plot([ks,ks],[0,s2],ls=(0,(2.2,2)),color=grey,lw=.57,zorder=4)
            a.annotate('SP critical',xy=(ks,s2),xytext=(ks-.00057,1.13),
                        color=c,fontsize=10.35,ha='right',va='center',
                        arrowprops=dict(arrowstyle='-',color=c,lw=.59,shrinkA=1.6,shrinkB=3.0))
            txt(ks+.00066,.18,r'$\gamma_*$',navy,9.4)

