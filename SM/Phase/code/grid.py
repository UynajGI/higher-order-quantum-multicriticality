"""Coexistence square, generalized jump and barrier on the E3=1.2 cut."""
from model import F, U, X, matter, mp, np, qt, save, solve


def surface(row, r):
    m, n, q, d, s, y = map(float, row)
    D8 = matter(m, n)
    D = U.dag()*D8*U
    alpha = 1/np.sqrt(q)
    basis, targets, energies = [], [], []
    for x in sorted({sign*np.sqrt(q*v) for v in (s, y) for sign in (-1, 1)}):
        energies.append(abs((D8+x*X).eigenenergies()[0]+x*x/q+d))
        e, states = (D+x*F).eigenstates()
        g = states[0]
        basis.append(g)
        targets.append(-alpha*x*g)
        if r == 1 or x == 0:
            gp = sum(u*(u.dag()*F*g/(e[0]-ej)) for u, ej in zip(states[1:], e[1:]))
            basis.append(gp)
            targets.append(-alpha*(g+x*gp))
    V, W = [np.column_stack([v.full()[:, 0] for v in columns]) for columns in (basis, targets)]
    L = qt.Qobj(np.linalg.solve(V.T, W.T).T)
    linear = (alpha*(L+L.dag())-F).full()
    constant = (L.dag()*L-D-d*qt.qeye(4)).full()
    x = .7
    e, g = (D+x*F).groundstate()
    leak = (L*g-g*qt.expect(L, g)).norm()**2
    rhs = e+x*x/q+d-q/4*(qt.expect(F, g)+2*x/q)**2
    return [max(energies), np.abs(linear).max(), np.abs(constant).max(), abs(leak-rhs),
            np.linalg.cond(V)], [leak, rhs, *L.full().real.ravel()]


def barrier(row):
    m, n, q, d, a, b = row
    # Implicit differentiation of det[D+xF+(s-epsilon)I] at fixed epsilon.
    t, h = 1-4*m+2*n, 3+2*n
    v = 4+t-h
    def determinant(s, shift):
        z = s+shift
        return z*(z+t)*(z+v)*(z+h)-q*s*(10*z*z+(3*t+3*v+7*h)*z+3*v*h)+9*(q*s)**2
    if a == b:
        s, shift = b, d
    else:
        s, shift = mp.findroot(lambda u, w: (determinant(u, w), mp.diff(lambda z: determinant(z, w), u)),
                               ((a+b)/2, d), maxsteps=40)
    x = mp.sqrt(q*s)
    return [x, d-shift, (matter(m, n)+float(x)*X).eigenenergies()[0]+float(s+d)]


def main():
    rows, jumps, barriers = [], [], []
    for i in range(25):
        h = mp.mpf(i+3)/10
        row = None
        for j in range(25):
            r = mp.mpf(j)/24
            row = solve(h, r, row)
            m, n, q, d, a, b = row
            residuals, jump = surface(row, r)
            rows.append([h, r, h-2-4*m, q, d, b, m, mp.sqrt(q)/2, *residuals])
            jumps.append([h, r, *jump])
            if i == 9:
                barriers.append([h, r, m, a, b, *barrier(row)])
    save(__file__, 'phase', 'h r t q d s2 lambda2 gamma energy linear constant leakage condition', rows)
    save(__file__, 'jumps', 'h r leak rhs '+' '.join(f'L{i}{j}' for i in range(4) for j in range(4)), jumps)
    save(__file__, 'barriers', 'h r lambda2 n1 n2 x_barrier height height_qutip', barriers)


if __name__ == '__main__':
    main()
