"""Project the 18 archived states, preferring fresh solutions in data/raw if present."""
import csv
from pathlib import Path
from joint import branch_weights, operators, np, qt

DATA = Path(__file__).resolve().parent.parent/'data'


def save(name, rows):
    with (DATA/name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def project(e, k, n, r):
    tag = f'{e}_{n}_{r:g}_{k:g}'
    path = DATA/'raw'/f'8_{tag}.npz'
    if not path.exists():
        path = DATA/'neon'/f'{tag}.npz'
    with np.load(path) as archive:
        density = archive['rho']
    h, a, s, number = operators(8, e, n, r)
    state = qt.Qobj(density, dims=h.dims)
    defect = -1j*(h@state-state@h)
    for jump in (a, np.sqrt(k)*s):
        prod = jump.dag()*jump
        defect += jump@state@jump.dag()-.5*(prod@state+state@prod)
    photons = qt.expect(number, state)
    row = dict(eta=e, rate=k, N=n, r=r, n_ss=photons)
    grids = [dict(**row, nodes=n+m, **branch_weights(dict(phi=8, **row), density, m))
             for m in (64, 96, 128)]
    keys = ['w0','w1','w2','w3']
    row.update({key:grids[-1][key] for key in keys})
    idx = np.arange(4*n)
    parity = (idx//4+idx%4)%2
    least = min(np.linalg.eigvalsh(density[np.ix_(parity==i, parity==i)])[0] for i in (0, 1))
    row.update(excited=1-row['w0'], residual=defect.norm('fro'), mineig=least,
               top4=state.diag()[-16:].sum().real, trace=state.tr().real,
               sumw=sum(row[key] for key in keys),
               node_error=max(abs(row[key]-grids[0][key]) for key in keys),
               number_error=abs(photons-np.einsum('ij,ji',number.full(),density)))
    return row, grids


if __name__ == '__main__':
    rows, grids = [], []
    with (DATA/'neon'/'quad.csv').open() as f:
        for source in csv.DictReader(f):
            e,n,r,k = source['id'].split('_')
            row, nodes = project(int(e),float(k),int(n),float(r))
            rows.append(row)
            grids.extend(nodes)
    rows.sort(key=lambda row:(row['eta'],row['rate'],row['N']))
    selected = {(row['eta'],row['rate']):row for row in rows}
    save('all.csv', rows)
    save('selected.csv', list(selected.values()))
    save('grids.csv', grids)
