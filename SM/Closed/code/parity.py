import csv
from pathlib import Path
import numpy as np
import qutip as qt
from scipy.optimize import brentq
from scipy.sparse.linalg import eigsh
from spins import X8, I8, P, matter


def scan(N):
    a = qt.destroy(N)
    h = qt.tensor(qt.num(N), I8) + 24 * qt.tensor(qt.qeye(N), matter(-1.4, -.9))
    c = np.sqrt(24) * qt.tensor(a + a.dag(), X8)
    pi = qt.tensor(qt.qdiags((-1.)**np.arange(N), 0), P).diag()

    def block(op, sign):
        take = np.flatnonzero(pi == sign)
        return op.to('csr').data.as_scipy().real[take][:, take].tocsc()

    blocks = [(block(h, sign), block(c, sign)) for sign in (-1, 1)]
    seed = np.random.default_rng(332).normal(size=4*N)

    def levels(g, i=0):
        H, C = blocks[i]
        E, V = eigsh(H + g*C, k=2, sigma=-1., tol=1e-14, v0=seed)
        return *E, np.diff(np.sum(V * (C @ V), axis=0))[0]

    optimum = brentq(lambda g: levels(g)[2], .6315, .6355, xtol=1e-15)
    for i, g in enumerate([*np.linspace(.6315, .6355, 161), optimum]):
        a0, a1, _ = levels(g)
        b0, b1, _ = levels(g, 1)
        yield [24, N, -1.4, -.9, np.sqrt(.4), g, a0, a1, b0, b1, a1-a0, b0-a0, int(i == 161)]


if __name__ == '__main__':
    out = Path(__file__).resolve().parents[1] / 'data'
    out.mkdir(exist_ok=True)
    with (out/'parity.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow('eta N lambda2 lambda3 gamma_c gamma E0_minus E1_minus E0_plus E1_plus gap_minus opposite_splitting optimized'.split())
        for N in (112, 144):
            writer.writerows(scan(N))
