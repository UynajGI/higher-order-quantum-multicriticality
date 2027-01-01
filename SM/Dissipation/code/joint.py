import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var]='1'
import csv, sys, time
try:
    import resource
except ImportError:
    resource = None  # Memory reporting is optional on Windows.
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
import qutip as qt

ROOT=Path(__file__).resolve().parent
PARAMS={4:(0,0),6:(0,.25),8:(-.5,0)}


def order_grid(n,band):
    rank=np.empty((n,n),int)
    def split(x,y,w,h,start):
        if max(w,h)<=6:
            rank[x:x+w,y:y+h]=np.arange(start,start+w*h).reshape(w,h)[::-1,::-1]
            return start+w*h
        if w>=h:
            m=(w-band)//2
            a=split(x+m+band,y,w-m-band,h,start)
            b=split(x,y,m,h,a)
            return split(x+m,y,band,h,b)
        m=(h-band)//2
        a=split(x,y+m+band,w,h-m-band,start)
        b=split(x,y,w,m,a)
        return split(x,y+m,w,band,b)
    split(0,0,n,n,0)
    idx=np.arange(1,8*n*n)
    return idx[np.argsort(rank[(idx//(2*n))//2%n,idx%(2*n)//2],kind='stable')]


def matter(p):
    j,k=PARAMS[p]
    def local(op,i):
        return qt.tensor([op if i==l else qt.qeye(2) for l in range(3)])
    z=[local(qt.sigmaz(),i) for i in range(3)]
    sm=sum(local(qt.sigmam(),i) for i in range(3))
    d=sum(z)/2+j*(z[0]*z[1]+z[1]*z[2]+z[0]*z[2])+k*z[0]*z[1]*z[2]
    vectors=[qt.tensor([qt.basis(2,1)]*3)]
    for _ in range(3):
        vectors.append((sm.dag()*vectors[-1]).unit())
    U=qt.Qobj(np.column_stack([v.full() for v in vectors]),dims=[[2]*3,[4]])
    sz=U.dag()*d*U
    sz=sz-sz[0,0]
    return sz,U.dag()*sm*U,np.sqrt(5*sz[1,1].real/48)


def operators(p,e,n,r):
    sz,sm,g=matter(p)
    c=qt.destroy(n+2)
    a=np.exp(1j*np.arctan(.5))*(np.cosh(r)*c+np.sinh(r)*c.dag())
    number=qt.Qobj((a.dag()*a).to('csr').data.as_scipy()[:n,:n])
    a=qt.Qobj(a.to('csr').data.as_scipy()[:n,:n])
    I,J=qt.qeye(n),qt.qeye(4)
    photons=qt.tensor(number,J)
    h=photons+e*qt.tensor(I,sz)+g*np.sqrt(e)*qt.tensor(a+a.dag(),sm+sm.dag())
    return h,qt.tensor(a,J),qt.tensor(I,sm),photons


def blocks(op,indices,flip):
    a=op.to('csr').data.as_scipy()
    return [qt.Qobj(a[idx][:,indices[i^flip]]) for i,idx in enumerate(indices)]


def generator(h,jump,indices):
    diag=blocks(-.5*jump.dag()*jump if h is None else -1j*h-.5*jump.dag()*jump,indices,0)
    cross=blocks(jump,indices,1)
    mats=[[None,None],[None,None]]
    for i in (0,1):
        mats[i][i]=(qt.spre(diag[i])+qt.spost(diag[i].dag())).to('csr').data.as_scipy()
        mats[i][1-i]=qt.sprepost(cross[i],cross[i].dag()).to('csr').data.as_scipy()
    return sp.bmat(mats,format='csr')


def solve_group(args):
    p,e,n,r,rates=args
    tag=f'{p}_{e}_{n}_{r:g}'
    begin=time.monotonic()
    def info(*items):
        print(tag,round(time.monotonic()-begin,1),round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,2) if resource else "n/a",*items,flush=True)
    info('start',len(rates))
    h,a,s,photons=operators(p,e,n,r)
    i=np.arange(4*n)
    indices=[i[(i//4+i%4)%2==par] for par in (0,1)]
    perm=order_grid(n,2 if r else 1)
    base=generator(h,a,indices)
    rhs=-base[:,0].toarray().ravel()[perm]
    A=base[perm][:,perm].tocsc()
    del base
    col=generator(None,s,indices)
    assert col[:,0].nnz==0 or abs(col[:,0]).max()==0
    B=col[perm][:,perm].tocsr()
    del col
    ref=.001 if len(rates)>1 else rates[0]
    info('matrix',A.shape,A.nnz)
    lu=splu((A+ref*B).tocsc(),permc_spec='NATURAL',diag_pivot_thresh=1e-5)
    info('LU',lu.nnz)
    def inverse(b):
        y=lu.solve(b)
        return y+lu.solve(b-A@y-ref*(B@y))
    sol=inverse(rhs)
    norm=np.linalg.norm(sol)
    pending=set(rates)
    basis=[sol/norm]
    projected=np.zeros((162,161),complex)
    out=OUTPUT/f'{tag}_{rates[0]:g}.csv'
    with out.open('w',newline='') as f:
        writer=None
        for j in range(161):
            v=inverse(B@basis[j]) if len(rates)>1 else np.zeros_like(sol)
            for _ in range(2):
                for l,u in enumerate(basis):
                    d=np.vdot(u,v)
                    projected[l,j]+=d
                    v-=d*u
            length=np.linalg.norm(v)
            projected[j+1,j]=length
            m=j+1
            for k in sorted(pending):
                dk=k-ref
                coeff=np.linalg.solve(np.eye(m)+dk*projected[:m,:m],norm*np.eye(m,1))[:,0]
                if abs(dk*coeff[-1])*length>1e-13*norm: continue
                y=sum(z*u for z,u in zip(coeff,basis,strict=True))
                rho=np.zeros(8*n*n,complex)
                rho[0]=1
                rho[perm]=y
                density=np.zeros((4*n,4*n),complex)
                for idx,block in zip(indices,rho.reshape(2,2*n,2*n),strict=True):
                    density[np.ix_(idx,idx)]=block.T
                density/=np.trace(density)
                state=qt.Qobj((density+density.conj().T)/2,dims=h.dims)
                defect=-1j*(h@state-state@h)
                for jump in (a,np.sqrt(k)*s):
                    prod=jump.dag()@jump
                    defect+=jump@state@jump.dag()-.5*(prod@state+state@prod)
                residual=defect.norm('fro')
                if residual>2e-9 and len(rates)>1: continue
                least=min(np.linalg.eigvalsh(density[np.ix_(idx,idx)])[0] for idx in indices)
                row=dict(phi=p,eta=e,rate=k,N=n,r=r,n_ss=qt.expect(photons,state),residual=residual,min_eig=least,top4=state.diag()[-16:].sum().real,trace=state.tr().real,dimension=m,qutip=qt.__version__)
                if PROJECT:
                    np.savez_compressed(out.with_suffix('.npz'),rho=state.full())
                    row.update(seconds=time.monotonic()-begin,
                               peak_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20 if resource else '')
                    for extra in (64,128):
                        weights=branch_weights(row,state.full(),extra)
                        row.update({f'{key}_{extra}':val for key,val in weights.items()})
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                pending.remove(k)
            if not pending:break
            if m%10==0:info('Arnoldi',m,len(pending))
            basis.append(v/length)
    info('finished',m,'unresolved',sorted(pending))
    return tag,sorted(pending)


def branch_weights(row,rho,extra):
    p,e,N,r=(row[k] for k in ('phi','eta','N','r'))
    from scipy.linalg import eigh_tridiagonal
    d,s,g=matter(p)
    D,F=d.full().real,(s+s.dag()).full().real
    m=N+extra
    u,v=np.cosh(r),np.sinh(r)
    phase=np.exp(1j*np.arctan(.5))
    z=g*(phase*u+phase.conjugate()*v)/np.sqrt(e)
    x,R=eigh_tridiagonal(np.zeros(m),abs(z)*np.sqrt(np.arange(1,m)),lapack_driver='stev')
    V=np.exp(-1j*np.angle(z)*np.arange(m))[:,None]*R
    _,U=np.linalg.eigh(D+x[:,None,None]*F)
    wave=V[:N].conj().T
    diag=np.empty((m,4,4),complex)
    for i in range(4):
        for j in range(4):
            diag[:,i,j]=((wave@rho[i::4,j::4])*wave.conj()).sum(axis=1)
    density=np.einsum('xaj,xab,xbj->xj',U,diag,U).real
    weights=density.sum(axis=0)
    assert abs(weights.sum()-1)<1e-9 and density.min()>-1e-9
    result={f'w{i}':float(w) for i,w in enumerate(weights)}
    return result


PROJECT=True
OUTPUT=ROOT.parent/'data'/'raw'
if __name__=='__main__':
    OUTPUT.mkdir(exist_ok=True,parents=True)
    with (ROOT/'cases.csv').open() as f:
        cases=list(csv.DictReader(f))
    for index in sys.argv[1:] or range(len(cases)):
        t=cases[int(index)]
        solve_group((8,int(t['eta']),int(t['N']),float(t['r']),[float(t['rate'])]))
