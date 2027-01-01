"""Trace the zero-bias continuation of the weak/strong coexistence curve."""
import csv
from pathlib import Path
import numpy as np
from scipy.optimize import brentq,root
import geometry_solver as geo
ETAS=[2**j for j in range(8,17,2)]
from spins import spin, X
OUT=Path(__file__).resolve().parents[1]/'recomputed'; OUT.mkdir(exist_ok=True)
def write(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader();w.writerows(rows)
    print(name,len(rows),flush=True)


def detuning(z,e):
    n,l=z; s=geo.sp_surface(n,l); t=4*s.kappa**2
    u=t*t*s.H/2; D=t**4*(s.H**2/4-s.Q)
    m,v,k,d=map(float,(s.j2,s.j3,s.kappa,-s.energy))
    vals=(spin(m,v)+np.sqrt(u)*X).eigenenergies()+u/t+d
    A=16*u**2/t**4/np.prod(vals[1:]); width=(k*k/A)**(1/6)*e**(-1/3)
    return dict(mu=m,nu=v,kappa=k,d=d,ubar=u,D=D,A=A,width=width,tau_calc=-D/(2*u*width**2))

def trajectory(e):
    l=brentq(lambda l:geo.sp_surface(geo.cusp_n(l),l).j3+.90,.4,.6)
    z0=[geo.cusp_n(l),l]; rows=[]
    for sign in (-1,1):
        z=z0
        for i in range(0,81):
            tau=sign*i/20
            def residual(p):
                s=detuning(p,e);return [s['nu']+.90,s['tau_calc']-tau]
            sol=root(residual,z,tol=1e-11);z=sol.x
            if max(abs(np.array(residual(z))))>1e-8:
                print('fail',e,tau,z,detuning(z,e));break
            if i%10==0 and (i or sign==1):rows.append(dict(eta=e,tau=tau,**detuning(z,e)))
    return sorted(rows,key=lambda d:d['tau'])


if __name__=='__main__':
    rows=sum((trajectory(e) for e in ETAS),[])
    assert len(rows)==85
    write('d_parameters',rows)
