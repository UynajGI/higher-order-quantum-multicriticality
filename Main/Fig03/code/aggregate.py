import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent/'data'
POINTS = {4:'U', 6:'V', 8:'W'}
ETAS = (128, 256, 512, 1024)


def read(path):
    with (ROOT/path).open(newline='') as file:
        return list(csv.DictReader(file))


def save(name, rows):
    with (ROOT/name).open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def branch_data():
    rows = read('branch_checks.csv')
    assert len(rows) == 24
    selected = []
    for p in POINTS:
        for e in ETAS:
            pair = sorted((r for r in rows if int(r['phi'])==p and int(r['eta'])==e), key=lambda r:int(r['N']))
            low, high = pair
            change = abs(float(low['n0'])/float(high['n0'])-1)
            assert change < 1e-7
            selected.append(dict(**high, relative_change=change))
        n = [float(r['n0']) for r in selected[-4:]]
        print('a', p, n, 'slope', np.polyfit(np.log(ETAS), np.log(n), 1)[0])
    save('single_branch.csv',selected)
    return {int(r['phi']):float(r['n0']) for r in selected if int(r['eta'])==1024}


def joint_data():
    rows = [r for file in sorted(ROOT.glob('[468]_*.csv')) for r in read(file)]
    values = {(int(r['phi']),int(r['eta']),float(r['rate']),int(r['N'])):r for r in rows}
    assert len(values)==len(rows)
    for k in ('residual','top4','min_eig','trace','n_ss'):
        vals = np.array([float(r[k]) for r in rows])
        print(k, vals.min(), vals.max())
        assert np.isfinite(vals).all()
    assert all(abs(float(r['trace'])-1)<1e-10 and float(r['min_eig'])>-1e-8 and float(r['residual'])<2e-9 and float(r['n_ss'])>0 for r in rows)
    return values


def selected_states(values):
    selected = {}
    for (p,e,k,cut), row in sorted(values.items()):
        selected[p,e,k] = row
    assert len(selected) == 417
    assert sum(p == 8 and e == 256 for p,e,k in selected) == 35
    for (p,e,k),row in selected.items():
        if (p,e) == (8,256):
            assert int(row['N']) == (500 if k == .05 else 480) and float(row['r']) == 0
    return selected


def steady_data(selected):
    original = read('steady.csv')
    rows, fits = [], []
    for p,point in POINTS.items():
        for k in (0.,.05):
            n = []
            for e in ETAS:
                old, = [r for r in original if r['point']==point and float(r['kcol_over_wc'])==k and int(r['eta'])==e]
                new = selected[p,e,k]
                photon = float(new['n_ss'])
                n.append(photon)
                before = float(old['n_ss'])
                rows.append(dict(point=point, eta=e, kcol_over_wc=k, n_ss=photon, N=new['N'], r_s=new['r'], old=before, relative=abs(photon/before-1), residual=new['residual']))
            fits.append(dict(point=point, rate=k, exponent=np.polyfit(np.log(ETAS),np.log(n),1)[0]))
    print('c', len(rows), max(r['relative'] for r in rows), fits)
    save('steady_qt.csv',rows)
    save('fits.csv',fits)


def regression(n):
    slope, offset = np.polyfit(np.log(ETAS[1:]),np.log(n),1)
    se = np.linalg.norm(np.log(n)-offset-slope*np.log(ETAS[1:]))/(np.log(2)*np.sqrt(2))
    return slope,se


def scan_data(values,selected,ref):
    scan,checks,extra = [],[],[]
    for old in read('midpoint.csv'):
        p,k = int(old['phi']),float(old['k'])
        n = []
        for e in ETAS[1:]:
            row = selected[p,e,k]
            val = float(row['n_ss'])
            before = float(old[f'n{e}'])
            n.append(val)
            checks.append(dict(**row,old=before,absolute=abs(val-before),relative=abs(val/before-1)))
        slope,se = regression(n)
        scan.append(dict(phi=p,k=k,alpha=slope,se=se,Q=n[-1]/ref[p],n0=ref[p],n256=n[0],n512=n[1],n1024=n[2],N256=selected[p,256,k]['N'],old_alpha=old['alpha'],abs_alpha_diff=abs(slope-float(old['alpha'])),old_se=old['se'],old_ratio=old['Q']))
        if p==8:
            low=float(values[p,256,k,174]['n_ss'])
            revised=float(values[p,256,k,480]['n_ss'])
            slope174,_=regression([low,*n[1:]])
            slope480,se480=regression([revised,*n[1:]])
            extra.append(dict(k=k,n174=low,n480=revised,relative_to_480=low/revised-1,slope174=slope174,slope480=slope480,delta=slope480-slope174,se480=se480))
    assert len(scan)==137 and len(checks)==411
    save('scan_qt.csv',scan)
    save('pointwise.csv',checks)
    if extra:
        save('cutoff_comparison.csv',extra)
        print('cutoff',len(extra),max(extra,key=lambda r:abs(r['delta'])),[r for r in extra if r['k'] in [0,.05]])
    print('d',max(r['relative'] for r in checks),max(r['abs_alpha_diff'] for r in scan),max(abs(float(r['old_se'])-r['se']) for r in scan))
    print('ratios',[(r['phi'],r['old_ratio'],r['Q']) for r in scan if r['k']==.05])


if __name__=='__main__':
    ref = branch_data()
    values = joint_data()
    assert len(values)==454
    selected = selected_states(values)
    scan_data(values,selected,ref)
    steady_data(selected)
