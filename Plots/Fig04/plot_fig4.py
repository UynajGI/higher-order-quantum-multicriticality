from pathlib import Path
from matplotlib.transforms import Bbox
from phase_map import (mpl,plt,np,W,H,ink,grey,red,navy,teal,amber,mix)
from photon_panels import draw_scans
here=Path(__file__).resolve().parent
folder=here.parents[1]/'Main'/'Fig04'/'data'
mpl.rcParams.update({'path.simplify':False,'lines.solid_joinstyle':'round'})
fig=plt.figure(figsize=(W/72,H/72))
minima=np.genfromtxt(folder/'minima.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
curves=np.genfromtxt(folder/'profile_samples.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
ca,mid,sp=[minima[minima['segment']==part] for part in ('CEP','coexistence','SP')]
ip=len(mid)//2
A,P,B=mid[0],mid[ip],mid[-1]
am,pm,bm=A['mu'],P['mu'],B['mu']
gold='#AE6A00';paper='#FFFFFF';grey2='#738797'
def panel(x,y,w,h):return fig.add_axes((x/W,y/H,w/W,h/H))
# Each half of each route uses the stored full-model solutions. The
# interpolation parameter controls only the vertical offset of each trace.
def roots(row):return (row['x_inner_abs'],row['x_outer_abs'])
def profile(route,k):
    segment=curves[(curves['path']==('PA','PB')[route]) & (curves['index']==k)]
    return segment['x'],segment['plot_height']
def stack(r):
    start=mid[ip::-1] if r==0 else mid[ip:]
    end=ca[::-1] if r==0 else sp
    return np.r_[np.linspace(0,1,len(start)),np.linspace(1,2,len(end))[1:]],np.concatenate((start,end[1:]))
ax=panel(0,140,W,180)
ax.set(xlim=(0,W),ylim=(0,180))
ax.axis('off')
def txt(x,y,s,c=ink,sz=8,ha='center',bold=False,**kw):
    ax.text(x,y,s,fontsize=max(sz,10.55),weight='bold' if bold else 'normal',color=c,ha=ha,va='center',zorder=120,**kw)
def line(x,y,c,lw,z,**kw):ax.plot(x,y,color=c,lw=lw,zorder=z,**kw)
def tone(t,c):return mix(gold,c,t) if t<=1 else mix(c,teal,t-1)
def center(t,r):return (107.+9*(1-t) if r==0 else 401.-9*(1-t)),16+59*t
dx=60.;dy=18.
def trace(r,j,ts,rows,c):
    xy=np.array([(center(t,r)[0]+np.sign(j)*dx*roots(row)[abs(j)-1],center(t,r)[1]) for t,row in zip(ts,rows)])
    line(*xy.T,paper,2.25,81)
    line(*xy.T,c,1.02,82)
def panel_id(x,y,letter):
    fig.text(x/W,y/H,'('+letter+')',ha='left',va='center',fontsize=11.35,fontweight='bold',color=ink)
for x,y,ltr in [(3,309,'a'),(277,309,'b'),(3,134,'c'),(177.5,134,'d'),(345.5,134,'e')]:
    panel_id(x,y,ltr)
for route,col in enumerate([red,navy]):
    xc=107. if route==0 else 401.
    title=r'A  ·  CEP    $\Delta\gamma=0$' if route==0 else r'B  ·  SP critical    $\Delta n_\eta=0$'
    txt(xc,169,title,col,9.5,bold=True)
    ts,rows=stack(route)
    for k,t in enumerate(np.linspace(0,2,21)):
        x,y=profile(route,k)
        X,Y=center(t,route)
        c=tone(t,col);key=k%10==0
        xp=X+x*dx;yp=Y+y*dy
        fill=mix(c,paper,.835 if key else .94)
        ax.fill_between(xp,Y,yp,color=fill,edgecolor='none',zorder=3*(20-k)+1)
        line([xp[0],xp[-1]],[Y,Y],mix(grey,paper,.5 if key else .82),.48,3*(20-k)+2)
        line(xp,yp,c if key else mix(c,paper,.59),1.42 if key else .5,3*(20-k)+3)
    for k in (1,2):
        x,y=profile(route,k*10)
        X,Y=center(k,route)
        line(X+x*dx,Y+y*dy,tone(k,col),1.42,76)
    for j in [-2,-1,1,2]:trace(route,j,ts[ts<=1],rows[ts<=1],col)
    for j in [-2,2] if route else [-2,1,2]:trace(route,j,ts[ts>=1],rows[ts>=1],teal)
    for k in range(3):
        cc=[gold,col,teal][k]
        js=[-2,-1,1,2] if k==0 else ([-2,1,2] if route==0 else [-2,2]) if k==1 else [1]
        for j in js:
            rx,ry=center(k,route)
            rx+=np.sign(j)*dx*roots(rows[np.argmin(abs(ts-k))])[abs(j)-1]
            ax.plot(rx,ry,marker='D' if k==2 else ('s' if k==1 and route==0 else 'o'),ms=[4.8,5.2,6.2][k],mec=paper,mew=.75,mfc=cc,lw=0,zorder=99)
    xlast=xc+(-9 if route==0 else 9)
    txt(xlast,146,r'$\phi^8$',teal,11.9)
    def arrow(x1,y1,x2,y2):
        ax.annotate('',xy=(x2,y2),xytext=(x1,y1),zorder=95,arrowprops=dict(arrowstyle='->',color=grey,lw=.68,shrinkA=0,shrinkB=0))
    arrow(xlast+61,146,xlast+78,146)
    txt(xlast+83,146,r'$x$',grey,10)
    arrow(xlast-74,136,xlast-74,148)
    txt(xlast-74,154,r'$\Delta V$',grey,9)
txt(255,28,r'P  $({\times}3)$',gold,9.2,bold=True)
txt(255,15,'4 wells',ink,8.6,bold=True)
for sign,col,name,xx in [(-1,red,'A',227.7),(1,navy,'B',282.3)]:
    txt(xx,90,name,col,9.1,bold=True)
    txt(xx,78,'3 wells' if sign<0 else '2 wells',col,8.6,bold=True)
    ax.annotate('',xy=(xx,69),xytext=(255+3*sign,35),arrowprops=dict(arrowstyle='->',color=col,lw=.9,connectionstyle='arc3,rad='+str(sign*.19)))
    ax.annotate('',xy=(255+3*sign,126),xytext=(xx,98),arrowprops=dict(arrowstyle='->',color=teal,lw=.9,connectionstyle='arc3,rad='+str(sign*.19)))
txt(255,147,'1 well',teal,8.8,bold=True)
txt(255,134.5,'Octic point',ink,8)
draw_scans(fig,folder)
fig.savefig(here/'Fig4.pdf',bbox_inches=Bbox.from_extents(0.,0.,510/72,320/72),
            metadata={'CreationDate':None})
fig.savefig(here/'Fig4.png',bbox_inches=Bbox.from_extents(0.,0.,510/72,320/72),dpi=288,facecolor='white')
plt.close(fig)
