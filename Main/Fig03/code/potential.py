"""Adiabatic branches, displaced wells and collective relaxation strengths."""
import csv
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'SM'/'Dissipation'/'code'))
from joint import matter, np, qt
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent.parent/'data'


def calculate():
    x = np.linspace(-1.1, 1.1, 1601)
    columns = [x]
    wells, transitions, branches = [], [], []
    for p in (4, 6, 8):
        d, s, g = matter(p)
        f = s+s.dag()
        c = 3/d[1, 1].real
        eps = np.array([(d+t*f).eigenenergies() for t in x])
        energies = eps+c*x[:, None]**2
        for t, levels, phi in zip(x, eps, energies):
            branches.append([p, t, *levels, *phi])
        columns.append(energies[:, 1]-d[1, 1].real+1)
        if p == 8:
            columns.append(energies[:, 0])

        def derivative(t):
            return 2*c*t+qt.expect(f, (d+t*f).eigenstates()[1][1])

        root = brentq(derivative, 1e-5, 1.1) if p != 4 else 0.
        for t in ([-root, root] if root else [0.]):
            levels, vectors = (d+t*f).eigenstates()
            for i, source in enumerate(vectors):
                for j, dest in enumerate(vectors):
                    transitions.append([p, g, t, i, j, levels[i]+c*t*t,
                                        abs(dest.dag()*s*source)**2, qt.__version__])
            if t > 0:
                wells.append((p, t, levels[1]+c*t*t-d[1, 1].real+1))
    for name, header, values in [
        ('potentials_qt', 'x,phi4_j1,phi6_j1,phi8_j1,phi8_j0', np.column_stack(columns)),
        ('wells_qt', 'phi,x,y', wells),
        ('branches', 'phi,x,eps0,eps1,eps2,eps3,Phi0,Phi1,Phi2,Phi3', branches),
        ('returns', 'phi,gamma_b,x,source,destination,Phi_source,Sminus_squared,qutip', transitions),
    ]:
        with (ROOT/f'{name}.csv').open('w', newline='') as out:
            out.write(header+'\n')
            csv.writer(out).writerows(values)


if __name__ == '__main__':
    calculate()
