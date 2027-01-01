"""Endpoint continuation adapted from Story V3 SM/v295/scaling.py."""
import csv
from pathlib import Path
from mpmath import mp

OUT = Path(__file__).resolve().parents[1] / "data"
OUT.mkdir(exist_ok=True)
F = mp.mpf('0.5')


def residual(t, h, q, d, H, K):
    # Continuant for det[diag(d+s+gap) + sqrt(q*s) X].
    v = 4+t-h
    p = [1]
    prev = []
    for gap, weight in zip((0, t, v, h), (0, 3, 4, 3)):
        new = [0]*(len(p)+1)
        for i, c in enumerate(p):
            new[i] += (d+gap)*c
            new[i+1] += c
        for i, c in enumerate(prev):
            new[i+1] -= weight*q*c
        prev, p = p, new
    return p[3]+2*H, p[2]-H**2-2*K, p[1]+2*H*K, p[0]-K**2


def record(t, h, q, d, H, K, r=None):
    if r is None:
        r = (H-mp.sqrt(H*H-4*K))/(H+mp.sqrt(H*H-4*K))
    s2 = H/(1+r)
    err = max(map(abs, residual(t, h, q, d, H, r*s2**2)))
    gc = mp.sqrt(t/3)/2
    gamma = mp.sqrt(q)/2
    return dict(lambda2=(h-2-t)/4, lambda3=(h-3)/2, t=t, h=h, q=q, d=d,
                s1=r*s2, s2=s2, r=r, gamma_c=gc, gamma=gamma,
                delta=(q-t/3)/(4*(gamma+gc)), coeff_error=err)


def octic(z, branch, middle=None):
    def unpack(L, J, D, A, B):
        h = 3-z-2*L*z**2
        t = h+4*z
        return t, h, t/3+J*z**3, D*z**4, A*z, B*z**2

    def equations(L, J, D, A, B):
        c = residual(*unpack(L, J, D, A, B))
        constraint = {'CEP': B, 'SP': A*A-4*B, 'mid': L-middle if middle is not None else 0}
        return tuple(v/z**i for i, v in enumerate(c, 1)) + (constraint[branch],)

    # Start with interior-scale values. No asymptotic coefficient is held fixed.
    guess = (middle or F, F/5, F/20, 2, F)
    L, J, D, A, B = mp.findroot(equations, guess, tol=mp.eps**mp.mpf('.78'))
    if branch == 'CEP':
        J = D = B = mp.zero
    p = record(*unpack(L, J, D, A, B), {'CEP': 0, 'SP': 1}.get(branch))
    return p


def closing(h, r):
    e = mp.root(h, 4)

    def unpack(T, J, D, Y):
        t = 3+T*e**3
        y = Y*e**3
        return t, h, t/3+J*h, D*h*h, (1+r)*y, r*y*y

    def equations(*args):
        return tuple(c/e**i for c, i in zip(residual(*unpack(*args)), (3, 4, 8, 12)))

    sol = mp.findroot(equations, (5, F/2, F, 2/mp.sqrt(r)), tol=mp.eps**mp.mpf('.78'))
    return record(*unpack(*sol), r)


def compute(steps):
    rows = []
    for i in steps:
        z = mp.power(10, -mp.mpf(i)/8)
        a, b = octic(z, 'CEP'), octic(z, 'SP')
        w = a['lambda3']-b['lambda3']
        mid = (a['lambda3']+b['lambda3'])/2
        m = octic(z, 'mid', -(mid+z/2)/z**2)
        for label, p in zip(('CEP', 'SP', 'mid'), (a, b, m)):
            rows.append(dict(path=label, zeta=z, extension=-z/2, slope=-p['lambda3']/z,
                             width=w, width_ratio=w/z**2, f=(a['lambda3']-p['lambda3'])/w,
                             cubic_ratio=m['delta']/(F*z**3) if label == 'mid' else '', **p))
        h = z**4
        def cep_eq(T):
            t = 3+T*z**2
            return residual(t, h, t/3, 0, 2*(t-3)/3, 0)[1]/h

        t = 3+mp.findroot(cep_eq, (2, 3))*z**2
        p = record(t, h, t/3, 0, 2*(t-3)/3, 0, 0)
        rows.append(dict(path='closing_CEP', linear_ratio=p['delta']/h, **p))
        for label, r in [('fixed', F), ('merged', 1)]:
            p = closing(h, r)
            rows.append(dict(path=label, linear_ratio=p['delta']/h, **p))
    return rows


def save(name, rows):
    with (OUT/name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=dict.fromkeys(k for p in rows for k in p))
        writer.writeheader()
        for p in rows:
            writer.writerow({k: mp.nstr(v, 78) if isinstance(v, mp.mpf) else v for k, v in p.items()})


def spin_spectra(rows):
    import qutip as qt

    def sites(op):
        return [qt.tensor([op if i == j else qt.qeye(2) for i in range(3)]) for j in range(3)]

    a, b, c = sites(qt.sigmaz())
    # Only integer entries pass through double precision.
    Z, ZZ, ZZZ, X = [mp.matrix(op.full().real.tolist()) for op in
                     (a+b+c, a*b+b*c+c*a, a*b*c, sum(sites(qt.sigmax())))]
    checks = []
    for p in rows:
        l2, l3, q = p['lambda2'], p['lambda3'], p['q']
        D = Z/2+l2*ZZ+l3*ZZZ-(-3*F+3*l2-l3)*mp.eye(8)

        def energy(x):
            e, u = mp.eigsy(D+x*X)
            g = u[:, 0]
            return e[0]+x*x/q, 2*x/q+mp.fdot(g, X*g)

        outer = mp.sqrt(q*p['s2'])
        for x in sorted({mp.sqrt(q*p['s1']), outer}):
            v, grad = energy(x)
            # Record native QuTiP energies separately from mp refinement.
            H8 = (a+b+c)/2+float(l2)*(a*b+b*c+c*a)+float(l3)*a*b*c+float(x)*sum(sites(qt.sigmax()))
            raw = H8.eigenenergies()[0]
            left, gl = energy(x-outer/100)
            right, gr = energy(x+outer/100)
            checks.append(dict(path=p['path'], h=p['h'], lambda2=l2, lambda3=l3,
                               gamma=p['gamma'], x=x, V=v, qutip_unshifted_E0=raw, depth_error=abs(v+p['d']),
                               grad=grad, offset=outer/100, left_grad=gl, right_grad=gr,
                               left_rise=left-v, right_rise=right-v))
    save('spin.csv', checks)


def table(rows, steps):
    for i, key, limit in [(0, 'slope', F), (1, 'slope', F), (0, 'width_ratio', F/2),
                          (2, 'cubic_ratio', mp.one/36), (4, 'linear_ratio', F/8),
                          (5, 'linear_ratio', F/8)]:
        out = dict(path=rows[i]['path'], ratio=key, limit=limit)
        for k in (1, 4, 8):
            out[f'deviation_1e-{k}'] = rows[6*steps.index(8*k)+i][key]/limit-1
        yield out


if __name__ == '__main__':
    steps = [k/4 for k in range(32, 64)] + list(range(16, 65))
    for digits in (95, 130):
        mp.dps = digits
        rows = compute(steps)
        save('scaling.csv' if digits == 95 else 'scaling130.csv', rows)
        save(f'asymptotics{digits}.csv', list(table(rows, steps)))
        if digits == 130:
            spin_spectra([p for i in (8, 32, 64) for p in rows[6*steps.index(i):6*steps.index(i)+6]])
