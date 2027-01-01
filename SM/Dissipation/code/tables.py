from pathlib import Path
import math
import csv
import io

here=Path(__file__).resolve().parent.parent/'data'
data=here.parents[2]/'Main'/'Fig03'/'data'

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as src:
        return list(csv.DictReader(src))

def formatted(rows):
    f=io.StringIO()
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue()

def build():
    cuts=[]
    values=[]
    ratios=[]
    points=read(data/'single_branch.csv')
    full=read(data/'steady_qt.csv')
    etas=[128,256,512,1024]
    for name,order in zip('UVW',[4,6,8]):
        for rate in [None,0,.05]:
            if rate is None:
                rows=[r for r in points if int(r['phi'])==order]
            else:
                rows=[r for r in full if r['point']==name and float(r['kcol_over_wc'])==rate]
            rows.sort(key=lambda q:int(q['eta']))
            assert [int(q['eta']) for q in rows]==etas
            y=[float(q['n0' if rate is None else 'n_ss']) for q in rows]
            x=[math.log2(n) for n in y]
            slope=sum((j-1.5)*v for j,v in enumerate(x))/5
            stderr=math.sqrt(sum((v-sum(x)/4-slope*(j-1.5))**2 for j,v in enumerate(x))/10)
            row=dict(point=name,phi=order,signal='n0' if rate is None else 'n_ss',
                     kcol_over_wc='' if rate is None else rate)
            row.update({f'n_{eta}':n for eta,n in zip(etas,y)})
            row.update(slope=slope,standard_error=stderr,
                       reported=f'{slope:.5f}({round(stderr*100000)})')
            values.append(row)
            if rate is not None:
                for entry in rows:
                    cuts.append(dict(point=name,phi=order,kcol_over_wc=rate,
                                     eta=entry['eta'],N_osc=entry['N'],r_s=entry['r_s']))
    large=read(here/'octic_large_eta.csv')
    for seq in 'AB':
        prev=None
        for row in sorted((r for r in large if r['sequence']==seq),key=lambda q:int(q['eta'])):
            x=float(row['n'])
            eta=int(row['eta'])
            assert prev is None or eta==2*prev[0]
            ratios.append(dict(sequence=seq,eta=eta,N_osc=row['N'],r_s=row['r'],
                               n_ss=x,nu_loc='' if prev is None else math.log2(x/prev[1]),
                               n_ss_over_eta_075=x/eta**.75))
            prev=(eta,x)
    return {'basis.csv':cuts,'four_point_fits.csv':values,'local_slopes.csv':ratios}

if __name__=='__main__':
    for name,rows in build().items():
        (here/name).write_bytes(formatted(rows).encode('utf8'))
