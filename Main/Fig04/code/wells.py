"""Signed BO wells, profiles and equilibrium photon scans."""
import sys
from pathlib import Path
from scipy.optimize import brentq
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'SM/Phase/code'))
from model import F, U, X, matter, mp, np, qt, save, sections


def minima(ca, mid, sp):
    rows, spectra = [], []
    for name, segment in zip(('CEP', 'coexistence', 'SP'), (ca, mid, sp)):
        for i, (m, n, q, d, a, b) in enumerate(segment):
            D = matter(m, n)
            x1, x2 = mp.sqrt(q*a), mp.sqrt(q*b)
            rows.append([name, m, n, mp.sqrt(q)/2, -d, x1, x2, a, b, min(1-4*m+2*n, 2-4*m, 3+2*n)])
            for x in sorted({-x2, -x1, x1, x2}):
                e, states = (D+float(x)*X).eigenstates()
                spectra.append([name, i, x, e[0]+float(x*x/q), qt.expect(X, states[0])+float(2*x/q), *e])
    save(__file__, 'minima', 'segment mu nu kappa v_min x_inner_abs x_outer_abs s1 s2 min_gap_at_zero_field', rows)
    save(__file__, 'signed_wells', 'segment index x V slope E0 E1 E2 E3 E4 E5 E6 E7', spectra)


def profiles(ca, mid, sp):
    rows, samples = [], []
    for path, first, second in [('PA', mid[140::-14], ca[::-28]), ('PB', mid[140::14], sp[::28])]:
        for i, (m, n, q, d, a, b) in enumerate(first+second[1:]):
            D = U.dag()*matter(m, n)*U
            x1, x2 = mp.sqrt(q*a), mp.sqrt(q*b)
            mag = 3 if i == 0 else 1
            def potential(x):
                s = x*x/float(q)
                upper = (D+x*F).eigenenergies()[1:]+(s+float(d))
                return ((s-float(a))*(s-float(b)))**2/np.prod(upper)
            target = mp.mpf('1.26')*mp.mpf('.00183')/mag
            seed = brentq(lambda x: potential(x)-float(target), float(x2), 3.)
            # Refine the positive clipping point using det(V+d-target).
            t, v, h = 1-4*m+2*n, 2-4*m, 3+2*n
            def clip(x):
                z = x*x/q+d-target
                return z*(z+t)*(z+v)*(z+h)-x*x*(10*z*z+(3*t+3*v+7*h)*z+3*v*h)+9*x**4
            right = mp.findroot(clip, seed, solver='newton')
            rows.append([path, i, i/10, m, n, mp.sqrt(q)/2, -d, x1, x2, mag, right])
            xs = sorted([float(right*j/230) for j in range(-230, 231)]+list(map(float, [-x2, -x1, x1, x2])))
            for x in xs:
                value = potential(x)
                samples.append([path, i, x, value, mag*value/.00183])
    save(__file__, 'profiles', 'path index t mu nu kappa v_min abs_x1 abs_x2 height_magnification plot_xmax', rows)
    save(__file__, 'profile_samples', 'path index x delta_V plot_height', samples)


def scans(mid):
    events, rows, fields, apb, slopes = [], [], [], [], []
    for label, row, start in zip('APB', mid[::140], ('.629', '.613', '.596')):
        m, n, q, d, a, b = row
        D = matter(m, n)
        t, v, h = 1-4*m+2*n, 2-4*m, 3+2*n
        kc, ke = mp.sqrt(t/12), mp.sqrt(q)/2
        left = mp.mpf(start)
        right = left+mp.mpf('.008')
        events.append([label, m, n, kc, ke, ke-kc, a, b, b-a])
        apb.append([label, m, n, t, kc, ke, a, b, a/b])
        x1, x2 = mp.sqrt(q*a), mp.sqrt(q*b)

        def branch(x):
            # QuTiP selects the lowest eigenpair. Refine its energy -z and
            # Hellmann-Feynman derivative via the symmetric characteristic polynomial.
            e, g = (D+float(x)*X).groundstate()
            slope = qt.expect(X, g)
            if not x:
                return kc, mp.zero, e, slope
            def C(z):
                return 10*z*z+(3*t+3*v+7*h)*z+3*v*h
            def poly(z):
                return z*(z+t)*(z+v)*(z+h)-x*x*C(z)+9*x**4
            z = mp.findroot(poly, -float(e), solver='newton')
            k = mp.sqrt(mp.diff(poly, z)/(4*(C(z)-18*x*x)))
            return k, z, e, slope

        xmax = mp.findroot(lambda x: branch(x)[0]-right, (x2, 6*right**2), maxsteps=60)
        segments = [('NP', [(left, 0), (kc, 0)])]
        if label != 'A':
            segments.append(('SP1' if label == 'P' else 'SP_below_star',
                             [(ke if j == 320 else None, x1*j/320) for j in range(321)]))
        segments.append(({'A':'SP', 'P':'SP2', 'B':'SP_above_star'}[label],
                         [({0:ke, 320:right}.get(j), x2+(xmax-x2)*j/320) for j in range(321)]))
        for name, points in segments:
            for j, (fixed, x) in enumerate(points):
                k, z, e, slope = branch(x)
                k = fixed or k
                y = (x/(2*k))**2
                rows.append([label, name, m, n, k, y, x, y-z])
                slopes.append([label, name, j, x, e, slope, float(y)+e, slope+float(x/(2*k*k))])
        for x in np.linspace(0., 6*float(right)**2, 5001):
            fields.append([label, x, (D+x*X).eigenenergies()[0]])
    save(__file__, 'apb_events', 'point mu nu kappa_c kappa_event spacing n_left n_right jump', events)
    save(__file__, 'apb_scans', 'point branch mu nu kappa n_BO abs_x v_min', rows)
    save(__file__, 'apb_spectra', 'point branch index x E0 F_mean V slope', slopes)
    save(__file__, 'apb_fields', 'point x E0', fields)
    save(__file__, 'apb_table', 'point lambda2 lambda3 E1 gamma_c gamma_event n1 n2 r', apb)


if __name__ == '__main__':
    _, ca, mid, sp = sections()
    minima(ca, mid, sp)
    profiles(ca, mid, sp)
    scans(mid)
