from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'SM'/'Dissipation'/'code'))
import joint
ROOT=Path(__file__).resolve().parent.parent/'data'
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import qutip as qt

ETAS = (128, 256, 512, 1024)
B = .5


def solve(task):
    p, eta, cut, r = task
    d,s,g=joint.matter(p)
    # Evaluate the potential before projection so paths above the cutoff are included.
    c = qt.destroy(2*cut)
    a = np.exp(1j*np.arctan(B))*(np.cosh(r)*c + np.sinh(r)*c.dag())
    n = qt.Qobj((a.dag()*a).full()[:cut, :cut]).to('csr')
    x, vec = np.linalg.eigh((g/np.sqrt(eta)*(a+a.dag())).full())
    eps = np.linalg.eigvalsh(d.full().real+x[:, None, None]*(s+s.dag()).full().real)[:, 0]
    v = (vec[:cut]* (eta*eps)) @ vec[:cut].conj().T
    parity = np.arange(cut) % 2
    v[parity[:, None]!=parity] = 0
    h = n + qt.Qobj((v+v.conj().T)/2).tidyup(atol=1e-11).to('csr')
    jump = np.sqrt(2*B)*qt.Qobj(a.full()[:cut, :cut]).to('csr')
    rho = qt.steadystate(h, [jump], method='direct', solver='spsolve', permc_spec='NATURAL')
    residual = -1j*(h*rho-rho*h) + jump*rho*jump.dag() - .5*(jump.dag()*jump*rho+rho*jump.dag()*jump)
    result = dict(phi=p, eta=eta, N=cut, r=r, n0=qt.expect(n, rho), trace=rho.tr().real,
                  residual=residual.norm('fro'), min_eig=np.linalg.eigvalsh(rho.full())[0],
                  top4=rho.diag()[-4:].real.sum(), qutip=qt.__version__)
    print(result, flush=True)
    return result


def main():
    tasks = []
    for p in (8, 6, 4):
        for i, eta in reversed(list(enumerate(ETAS))):
            r = {4:.52, 6:.82, 8:.94}[p]+i*{4:.065, 6:.09, 8:.09}[p]
            low = {4:44, 6:56, 8:76}[p]+i*{4:4, 6:6, 8:10}[p]
            tasks.extend([(p, eta, low, r), (p, eta, low+16, r+.025)])
    with ProcessPoolExecutor(int(sys.argv[1]) if sys.argv[1:] else 1) as pool:
        rows = list(pool.map(solve, tasks))
    with (ROOT/'branch_checks.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for a,b in zip(rows[::2],rows[1::2]):
        print(a['phi'],a['eta'],b['n0'],abs(a['n0']/b['n0']-1),flush=True)


if __name__ == '__main__':
    main()
