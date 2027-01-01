import csv, os
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar

import argparse
ROOT=Path(__file__).resolve().parents[1]
cli=argparse.ArgumentParser(description="Joint CEP fit and frequency-block jackknife")
cli.add_argument('--data', type=Path, default=ROOT/'data')
cli.add_argument('--out', type=Path, default=ROOT/'recomputed')
args=cli.parse_args()
args.out.mkdir(parents=True,exist_ok=True)
def read(path):
    with open(args.data/path) as f:return [{k:float(v) if k!='method' else v for k,v in row.items()} for row in csv.DictReader(f)]
def write(name,rows):
    with open(args.out/(name+'.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader();w.writerows(rows)

etas=[256,1024,4096,16384,65536]
def fit(rows,omit):
    groups=[[r for r in rows if r['eta']==e] for e in etas if e!=omit]
    L=np.log([g[0]['eta'] for g in groups])[:,None]; L-=L.mean()
    def score(a,key):
        xs=[np.array([r['zeta']*r['eta']**a for r in g]) for g in groups]
        grid=np.geomspace(max(x[0] for x in xs),min(x[-1] for x in xs),120)
        H=np.log([PchipInterpolator(x,[r[key] for r in g])(grid) for x,g in zip(xs,groups)])
        b=-np.mean(L*H)/np.mean(L**2)
        return np.var(H+b*L,axis=0).mean(),b
    def best(fn):return minimize_scalar(fn,bounds=(.32,.49),method='bounded',options={'xatol':1e-12})
    scales={k:best(lambda a:score(a,k)[0]).fun for k in ('gap','delta_kappa')}
    a=best(lambda a:sum(score(a,k)[0]/s for k,s in scales.items())).x
    return [a]+[score(a,k)[1] for k in scales]


bc = read('bc.csv')
assert len(bc)==95
drops=np.array([fit(bc,e) for e in etas])
jack=np.sqrt(.8*((drops-drops.mean(axis=0))**2).sum(axis=0))
rows=[dict(method=method,y_zeta=a,y_Delta=b,y_kappa=c) for method,(a,b,c) in zip(
    ['joint','jackknife']+['omit_'+str(e) for e in etas],[fit(bc,None),jack,*drops])]
write('fit',rows)
for row in rows:print(row)
