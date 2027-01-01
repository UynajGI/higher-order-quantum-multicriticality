"""Tabulate v332 Fig. 2 coordinates and Sec. III E cutoff changes."""
import numpy as np
from limits import FIG, OUT, POINTS, read, save


def guides():
    fits, lines, inset = [], [], []
    for order, (g2, alpha, _) in POINTS.items():
        r = [v for v in read('a_threshold') if v['order'] == order]
        x, y = np.log([[v[k] for v in r] for k in ('eta', 'n')])
        s = (order-2)/(order+2)
        amp = np.exp(np.mean(y-s*x))
        for e in (214., 85000.):
            lines.append(dict(order=order, eta=e, exponent=s, amplitude=amp, n=amp*e**s))
        for count in (5, 3):
            u, v = [a[-count:]-a[-count:].mean() for a in (x, y)]
            slope = (u@v)/(u@u)
            se = np.linalg.norm(v-u*slope)/np.sqrt((count-2)*(u@u))
            fits.append(dict(order=order, ratios=count, slope=slope, residual_se=se))
        for delta in np.geomspace(.000115, .046, 160):
            density = (delta/(order*g2*alpha))**(2/(order-2))/(4*g2)
            inset.append(dict(order=order, delta=delta, leading_density=density))
    save('slopes', fits)
    save('a_guides', lines, FIG)
    save('a_asymptotes', inset, FIG)
    save('bc_display', [dict(eta=r['eta'], X=r['zeta']*r['eta']**.4,
                             gap_scaled=r['gap']*r['eta']**.59,
                             shift_scaled=r['delta_kappa']*r['eta']**1.19) for r in read('bc')], FIG)


def reductions():
    rows = []
    def add(source, key, name, nlo, nhi, lo, hi):
        rows.append(dict(source=source, point=key, observable=name, N_low=int(nlo), N=int(nhi),
                         low=lo, high=hi, absolute=abs(lo-hi), relative=abs(lo/hi-1) if hi else ''))

    for source, params, names in [('a_threshold', 'order eta', 'n var_n gap'),
                                  ('a_inset', 'order delta', 'n'),
                                  ('bc', 'eta X', 'gap delta_kappa'),
                                  ('d', 'eta tau', 'n gap product')]:
        for r in read(source):
            key = ' '.join(f'{k}={r[k]}' for k in params.split())
            for name in names.split():
                add(source, key, name, r['N_low'], r['N'], r['low_'+name], r[name])
    for r in read('d_theory'):
        add('d_theory', r['tau'], 'product', 100, 160, r['low_product'], r['product'])
    for source, key, fields, low, high in [('critical', 'order', 'mean variance gap', 100, 160),
                                           ('cep', 'X', 'f_Delta f_gamma', 100, 160),
                                           ('parity', 'gamma', 'E0_minus E1_minus E0_plus E1_plus', 112, 144)]:
        data = read(source, OUT)
        for lo, hi in zip(*[[v for v in data if v['N'] == n] for n in (low, high)], strict=True):
            opt = hi.get('optimized', 0)
            for name in ('gamma gap_minus opposite_splitting' if opt else fields).split():
                add(source, 'optimum' if opt else hi[key], name, low, high, lo[name], hi[name])
    save('cutoffs', rows)
    b = []
    for r in read('d'):
        if r['tau'] == 0:
            b.append(dict(eta=r['eta'], displayed=int(r['eta'] >= 4096), x_star=np.sqrt(r['ubar']),
                          C=r['A'], product=r['product'], low_product=r['low_product']))
    save('B_center', b)


if __name__ == '__main__':
    guides()
    reductions()
