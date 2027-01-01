"""Assemble the v332 open-system tables from QuTiP observables."""
import json
import math
from tables import here, data, read, formatted, build


def store(name, rows):
    (here/name).write_text(formatted(rows), encoding='utf8', newline='')


def record(i, case):
    e, n = int(case['eta']), int(case['N'])
    k, r = float(case['rate']), float(case['r'])
    tag = f'{e}_{n}_{r:g}_{k:g}'
    raw = here/'raw'/f'8_{tag}.csv'
    if raw.exists():
        row, = read(raw)
        origin = raw
        low = float(row['min_eig'])
        peak = row['peak_GiB']
    else:
        origin = here/'neon'/f'{tag}.json'
        row = json.loads(origin.read_text())
        low, peak = row['mineig'], row['GiB']
    return dict(phi=8, eta=e, rate=k, N=n, r=r, n=float(row['n_ss']),
                top4=float(row['top4']), residual=float(row['residual']), mineig=low,
                seconds=row['seconds'], peak_GiB=peak, qutip=row['qutip'], case=i,
                source=origin.relative_to(here).as_posix(), hilbert=4*n, linear=8*n*n-1)


def assemble():
    cases = read(here.parent/'code'/'cases.csv')
    runs = [record(i,c) for i,c in enumerate(cases)]
    store('runs.csv',runs)
    by_cut = {(r['eta'],r['N']):r for r in runs if r['rate']==.05}
    seq = []
    for j, (a,b) in enumerate([(144,168),(184,208),(222,246),(270,304),(324,372)]):
        for name,n in zip('AB',(a,b)):
            seq.append(dict(**by_cut[512*2**j,n],sequence=name))
    store('octic_large_eta.csv',seq)
    ref = {int(r['eta']):float(r['integral_photons']) for r in read(here/'stationary_integrals.csv') if r['phi']=='8'}
    bare = []
    for e,n in [(512,448),(512,512),(1024,560),(1024,704)]:
        row = by_cut[e,n]
        a = next(r['n'] for r in seq if r['eta']==e and r['sequence']=='A')
        bare.append(dict(phi=8,eta=e,rate=.05,N=n,bare=row['n'],Q=row['n']/ref[e],
                         squeezed=a,relative=row['n']/a-1,edge=row['top4']))
    store('octic_bare_check.csv',bare)
    for name,rows in build().items():
        store(name,rows)
    projection = []
    for r in read(here/'grids.csv'):
        if int(r['eta'])==256 and int(r['N']) in (464,500) and int(r['nodes'])==int(r['N'])+64:
            projection.append(dict(kcol_over_wc=r['rate'],gamma_b=math.sqrt(5/16),phi=8,b=.5,
                                   **{k:v for k,v in r.items() if k!='rate'}))
    store('branch_projection_W.csv',projection)
    selected = sorted((r for r in read(here/'selected.csv') if float(r['rate'])==0),key=lambda r:int(r['eta']))
    y = [math.log2(float(r['n_ss'])) for r in selected]
    slope = sum((i-1.5)*v for i,v in enumerate(y))/5
    store('cutoff_slope.csv',[dict(eta=r['eta'],N=r['N'],r=r['r'],n_ss=r['n_ss'],slope=slope) for r in selected])
    scan = read(data/'scan_qt.csv')
    store('sampled_extrema.csv',[(max if p=='4' else min)(
        (r for r in scan if r['phi']==p),key=lambda r:float(r['alpha'])) for p in '468'])


if __name__=='__main__':
    assemble()
