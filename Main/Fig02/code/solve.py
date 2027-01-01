import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import csv, time, argparse
from multiprocessing import Pool
import numpy as np
import scipy
from scipy.optimize import brentq, minimize_scalar
from scipy.sparse.linalg import eigsh
import qutip as qt

from spins import X, spin
ETAS=[256,1024,4096,16384,65536]
I=qt.qeye(4)

def well(S,k,tight=False):
    def energy(x):
        return (S+x*X).eigenstates()[0][0]+x*x/(4*k*k)
    sol=minimize_scalar(energy,method='bounded',bounds=(0,6*k*k),options={'xatol':1e-12} if tight else {})
    return sol.x,min(0.,sol.fun)

def sector(e,S,r,N):
    a=qt.destroy(N,dtype='csr')
    # Project the infinite squeezed number operator AFTER normal ordering.
    pair=a*a
    number=np.cosh(2*r)*qt.num(N,dtype='csr')+np.sinh(r)**2*qt.qeye(N)+.5*np.sinh(2*r)*(pair+pair.dag())
    levels=np.arange(N)
    take=(4*levels[:,None]+levels[:,None]%2+np.array([0,2])).ravel()
    def even(left,right):
        op=qt.tensor(left,right).to('csr').data.as_scipy()
        return qt.Qobj(op[take][:,take])
    n=even(number,I)
    h=n+even(qt.qeye(N),e*S)
    c=even(a+a.dag(),X)*(np.sqrt(e)*np.exp(r))
    return h,c,n

def levels(B,k,shift):
    h,c,n=B
    mat=(h+k*c).data.as_scipy().real.tocsc()
    w,V=eigsh(mat,k=2,sigma=shift,which='LM',tol=2e-13,ncv=24,v0=np.random.default_rng(20261228).normal(size=mat.shape[0]))
    assert w[0]>shift-1e-8
    return w,[qt.Qobj(v) for v in V.T],np.linalg.norm(mat@V-V*w,axis=0).max(),np.sum(V[-16:]**2,axis=0).max()

def measure(B,k,shift):
    w,states,res,tail=levels(B,k,shift)
    f=states[0]; n=B[2]; mean=qt.expect(n,f)
    return dict(n=mean,var_n=(n*f-mean*f).norm()**2,gap=w[1]-w[0],E0=w[0],residual=res,tail=tail)

def both(row,solver,keys):
    lo=solver(row['N_low']); hi=solver(row['N'])
    for key in keys:
        row['rel_'+('shift' if key=='delta_kappa' else key)]=abs(lo[key]/hi[key]-1)
    return dict(**row,**hi,**{'low_'+k:v for k,v in lo.items()})

def panel_d(row):
    e,m,v,k=[row[x] for x in ('eta','mu','nu','kappa')]
    S=spin(m,v); u=row['ubar']; D=row['D']; t=4*k*k
    low=-row['d'] if D>=0 else well(S,k)[1]
    row['N_low'],row['N']=(2*e,3*e) if e==256 else (3*e//2,2*e)
    def pencil(x):return S+x*X+(x*x/t+row['d'])*I
    row['det_error']=max(abs(np.linalg.det(pencil(x).full()).real-((x*x-u)**2-D)**2/t**4) for x in [0,.3,.8,1.1,1.5])
    row['A']=16*u*u/t**4/np.prod(pencil(np.sqrt(u)).eigenstates()[0][1:])
    row['width']=(k*k/row['A'])**(1/6)*e**(-1/3)
    row['tau_calc']=-D/(2*u*row['width']**2)
    def run(N):
        out=measure(sector(e,S,0,N),k,e*low-.500001)
        F=out['var_n']/out['n']
        return dict(**out,F=F,product=F*out['gap'])
    return both(row,run,['n','gap','product'])

def panel_a(args):
    p,e,delta=args
    m,v={4:(0.,0.),6:(0.,.25),8:(-.5,0.)}[p]
    S=spin(m,v); k=np.sqrt(S[1,1].real/12)*(1+delta)
    r=2.94 if delta else (p-2)*np.log(e)/(2*(p+2))+.6
    x,low=well(S,k,True) if delta else (0.,0.)
    lo,hi=(3500,4700) if delta else (280,352)
    row=dict(order=p,eta=e,delta=delta,mu=m,nu=v,kappa=k,r=r,N_low=lo,N=hi,n_bo=x*x/(4*k*k))
    out=both(row,lambda N:measure(sector(e,S,r,N),k,e*low-.500001),['n','gap'])
    out['n_c']=out['n']/e
    return out

def panel_bc(args):
    e,i=args; z=i/10*e**(-.4); m=-.5-z
    # n=0 limit of the Maxwell surface.
    def cep(l):
        V=4+(np.sqrt(3.)*(1-l))**2; U=np.sqrt(3.)**2
        t=4/(V+(l*l-1)*U)
        return (2-t*V)/4,(t*l*l*U-3)/2,np.sqrt(t)/2
    l=brentq(lambda l:cep(l)[0]-m,.68,1.,xtol=1e-15)
    _,v,k0=cep(l); S=spin(m,v); r=.3*np.log(e)+.6
    def run(N):
        B=sector(e,S,r,N)
        def shift(k):return e*well(S,k)[1]-.500001
        def derivative(y):
            k=k0+y*e**(-1.2)
            _,states,_,_=levels(B,k,shift(k))
            return np.diff(qt.expect(B[1],states))[0]
        left,right=derivative(0.),derivative(.28)
        assert left<0<right
        y=brentq(derivative,0.,.28,xtol=1e-11)
        dk=y*e**(-1.2); k=k0+dk
        return dict(kappa_star=k,delta_kappa=dk,grad_left=left,grad_right=right,grad_star=derivative(y),**measure(B,k,shift(k)))
    return both(dict(eta=e,X=i/10,zeta=z,mu=m,nu=v,kappa_CEP=k0,r=r,N_low=256,N=384),run,['gap','delta_kappa'])

def theory(t):
    def solve(N):
        a=qt.destroy(N+4); q=.45*(a+a.dag())/np.sqrt(2); p=-1j*(a-a.dag())/(.45*np.sqrt(2))
        H=p*p+t*q*q+q**4
        dense=H.full()[:N,:N]
        assert np.max(abs(dense-dense.T.conj()))<1e-9
        w,f=qt.Qobj((dense+dense.T.conj())/2).eigenstates(eigvals=2)
        v=qt.expect(qt.Qobj((q*q).full()[:N,:N]),f[0])
        gap=w[1]-w[0]
        assert abs(v.imag)<1e-13 and abs(gap.imag)<1e-13
        return v.real,gap.real,v.real*gap.real
    a,b=solve(100),solve(160)
    return dict(tau=t,var_q=b[0],gap=b[1],product=b[2],low_var_q=a[0],low_gap=a[1],low_product=a[2],abs_change=abs(a[2]-b[2]))

if __name__=='__main__':
    root = Path(__file__).resolve().parents[1]
    cli = argparse.ArgumentParser(description='Recompute the closed-system data in a new working tree')
    cli.add_argument('--workers',type=int,default=1)
    cli.add_argument('--parameters',type=Path,default=root/'data'/'d_parameters.csv')
    cli.add_argument('--out',type=Path,default=root/'recomputed')
    cli.add_argument('--panels',nargs='+',choices=('a','bc','d','theory'),default=['a','bc','d','theory'])
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    start=time.time();print(qt.__version__,scipy.__version__,np.__version__,flush=True)
    with open(args.parameters) as f:
        rows=[{k:int(v) if k=='eta' else float(v) for k,v in row.items()} for row in csv.DictReader(f)]
    with Pool(args.workers) as pool:
        def save(name,fn,tasks):
            key={'a_threshold':'a','a_inset':'a','bc':'bc','d':'d','d_theory':'theory'}[name]
            if key not in args.panels: return
            with open(args.out/(name+'.csv'),'w',newline='') as f:
                for i,row in enumerate(pool.imap(fn,tasks),1):
                    if i==1:
                        w=csv.DictWriter(f,fieldnames=row);w.writeheader()
                    w.writerow(row);f.flush()
                    if i%10==0 or i==len(tasks):print(name,i,round(time.time()-start,2),flush=True)
        orders=(4,6,8)
        save('a_threshold',panel_a,[(p,e,0.) for p in orders for e in ETAS])
        save('a_inset',panel_a,[(p,65536,x) for p in orders for x in np.geomspace(.000115,.046,10)])
        save('d',panel_d,rows)
        save('bc',panel_bc,[(e,i) for e in ETAS for i in range(2,21)])
        save('d_theory',theory,np.linspace(-4,4,321))
