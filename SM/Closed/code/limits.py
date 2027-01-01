"""v332 III B,C. Dimensionless limiting operators and finite-eta table columns."""
import csv
from pathlib import Path
import numpy as np
import qutip as qt
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[3]
FIG = ROOT/'Main/Fig02/data'
OUT = ROOT/'SM/Closed/data'
POINTS = {4: (1/12, 3., .25), 6: (1/8, 32/21, .29), 8: (1/4, 1/36, .39)}


def read(name, folder=FIG):
    with (folder/(name+'.csv')).open() as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def save(name, rows, folder=OUT):
    folder.mkdir(exist_ok=True, parents=True)
    with (folder/(name+'.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(name, len(rows), flush=True)


def oscillator(order, N, z=0.):
    g2, alpha, L = POINTS[order]
    a = qt.destroy(N+order)
    x = L*(a+a.dag())/np.sqrt(2)
    p = -1j*(a-a.dag())/(L*np.sqrt(2))
    x2 = x*x
    H = g2*p*p + alpha*x**order
    if z:
        H += (z*z*x**4 - z*x**6)/9

    def even(op):
        m = op.full()[:N:2, :N:2].real
        return qt.Qobj((m+m.T)/2)

    h, q, q4 = map(even, (H, x2, x2*x2))

    def levels(mu):
        e, v = (h-2*mu*q).eigenstates(eigvals=2)
        means = qt.expect(q, list(v))
        return e[1]-e[0], means[1]-means[0], means[0], qt.expect(q4, v[0])

    mu = brentq(lambda u: levels(u)[1], 0., .56, xtol=1e-13) if z else 0.
    gap, diff, mean, fourth = levels(mu)
    if z:
        return dict(mu_star=mu, f_gamma=mu/2, f_Delta=gap, diff_x2=diff)
    return dict(mean=mean/(4*g2), variance=(fourth-mean**2)/(4*g2)**2, gap=gap)


def tables():
    threshold, cep = [], []
    for N in (100, 160):
        for r in read('a_threshold'):
            if r['eta'] != 65536:
                continue
            p = int(r['order'])
            g2, alpha, L = POINTS[p]
            scale = r['eta']**((p-2)/(p+2))
            threshold.append(dict(order=p, lambda2=r['mu'], lambda3=r['nu'], gamma2=g2,
                                  alpha=alpha, L=L, N=N, **oscillator(p, N), eta=65536,
                                  N_ED=int(r['N']), ED_mean=r['n']/scale,
                                  ED_variance=r['var_n']/scale**2, ED_gap=r['gap']*scale))
        for r in read('bc'):
            if r['eta'] == 65536:
                z = r['X']
                cep.append(dict(X=z, in_table=int(z in (.2, 1., 2.)), N=N, L=.39,
                                **oscillator(8, N, z), eta=65536, N_ED=int(r['N']),
                                ED_Delta=r['gap']*65536**.6, ED_gamma=r['delta_kappa']*65536**1.2))
    save('critical', threshold)
    save('cep', cep)


if __name__ == '__main__':
    tables()
