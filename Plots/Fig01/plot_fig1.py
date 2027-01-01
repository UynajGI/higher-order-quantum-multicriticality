from pathlib import Path
from phase_map import mpl, plt, np, phase, ink, grey, red, navy, amber, mix
from phase_map import cep
from matplotlib.patches import Rectangle, ConnectionPatch
from matplotlib import patheffects as pe

out=Path(__file__).resolve().parent
out.mkdir(parents=True,exist_ok=True)
mpl.rcParams.update({'path.simplify':False,'lines.solid_joinstyle':'round'})
W,H=266,190
fig=plt.figure(figsize=(W/72,H/72))
data=out.parents[1]/'Main'/'Fig01'/'data'
boundary=np.loadtxt(data/'boundaries.csv',skiprows=1,delimiter=',',usecols=(2,0))
cut=np.loadtxt(data/'cut.csv',skiprows=1,delimiter=',',usecols=(1,2))
am,pm,bm=cut[:,0]
NU=cut[0,1]
gold='#AE6A00';paper='#FFFFFF';grey2='#738797'
def panel(x,y,w,h):return fig.add_axes((x/W,y/H,w/W,h/H))
mapax=panel(38,29,222,153.5)
phase(mapax,boundary)
def sp_mu(n):return np.interp(n,boundary[:,1],boundary[:,0])
# Arrowheads follow the actual boundary tangents.
for n,mu,c in [(-.60,cep,red),(-.466,sp_mu,navy)]:
    n0=n-.043
    a=mapax.annotate('',xy=(mu(n),n),xytext=(mu(n0),n0),zorder=17,
        arrowprops=dict(arrowstyle='-|>',mutation_scale=10.2,shrinkB=0,shrinkA=0,
        lw=.9,fc=c,ec=c))
    a.arrow_patch.set_path_effects([pe.withStroke(linewidth=1.65,foreground='white')])
xL=pm-.113;xR=pm+.113
yL=NU-.055;yR=NU+.055
mapax.add_patch(Rectangle((xL,yL),xR-xL,yR-yL,edgecolor=grey,facecolor='none',lw=.62,zorder=19))
mapax.plot([am,bm],[NU,NU],c=ink,lw=.8,zorder=20)
for mu,m,c,size in [(am,'s',red,3.0),(pm,'o',gold,3.65),(bm,'o',navy,3.25)]:
    mapax.plot(mu,NU,m,ms=size,mec='white',mew=.52,mfc=c,zorder=25)
# True enlargement with the fixed-nu cut.
ins=panel(137,33,117,44)
ins.set(xlim=(xL,xR),ylim=(yL,yR),xticks=[],yticks=[])
for side in ins.spines.values():
    side.set_color(grey2);side.set_linewidth(.48)
ns=np.linspace(yL,yR,141)
ins.fill_betweenx(ns,xL,cep(ns),color='#FBEFE9',lw=0)
ins.fill_betweenx(ns,sp_mu(ns),xR,color='#E6F0F8',lw=0)
ins.fill_betweenx(ns,cep(ns),sp_mu(ns),color=mix(amber,paper,.56),lw=0)
ins.plot(cep(ns),ns,c=red,lw=1.05)
ins.plot(sp_mu(ns),ns,c=navy,lw=1.05,ls=(0,(2.7,1.5)))
for mu,c in [(am,red),(bm,navy)]:
    ins.annotate('',xy=(mu,NU),xytext=(pm,NU),arrowprops=dict(arrowstyle='-|>',
        shrinkA=2.5,shrinkB=3.2,lw=1.17,mutation_scale=8.4,color=c),zorder=17)
for mu,marker,c,tx,ty,letter in [(am,'s',red,-.027,.011,'A'),(pm,'o',gold,0,.027,'P'),(bm,'o',navy,.031,.007,'B')]:
    ins.plot(mu,NU,marker,ms=5.4,mec='white',mew=.73,mfc=c,zorder=20)
    ins.text(mu+tx,NU+ty,letter,ha='center',va='center',c=c,fontsize=10.35,fontweight='bold')
ins.text(pm,NU-.032,r'$\lambda_3=-0.90$',va='center',ha='center',color=ink,fontsize=10.65)
con=ConnectionPatch((xR,yL),(0,1),'data','axes fraction',axesA=mapax,axesB=ins,color=grey2,lw=.55)
fig.add_artist(con)

assert 1.35<=W/H<=1.50
assert np.isclose(NU,-0.90) and am<pm<bm
assert not any(txt.get_text() in ('(a)','(b)') for txt in fig.texts+mapax.texts+ins.texts)
fig.savefig(out/'Fig1.pdf',metadata={'CreationDate':None,'Title':'Equilibrium phase diagram of the three-qubit model'})
fig.savefig(out/'Fig1.png', dpi=360, facecolor='white')
plt.close(fig)
print('Fig. 1: W/H = %.6f. At lambda_3 = %.2f, lambda_2(A,P,B) = %.10f, %.10f, %.10f.' % (W/H,NU,am,pm,bm))

