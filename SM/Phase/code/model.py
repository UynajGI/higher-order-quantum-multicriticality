"""Three Pauli spins, symmetric isometry and exact BO square coefficients."""
import csv
from pathlib import Path
import numpy as np
import qutip as qt
from mpmath import mp

mp.dps = 65
I = qt.qeye([2]*3)


def sites(op):
    return [qt.tensor([op if i == j else qt.qeye(2) for i in range(3)]) for j in range(3)]


z1, z2, z3 = sites(qt.sigmaz())
Z = (z1+z2+z3)/2
ZZ = z1*z2+z2*z3+z3*z1
ZZZ = z1*z2*z3
X = sum(sites(qt.sigmax()))
raise_spin = sum(sites(qt.sigmap()))
kets = [qt.tensor([qt.basis(2, 1)]*3)]
for _ in range(3):
    kets.append((raise_spin*kets[-1]).unit())
U = qt.Qobj(np.hstack([ket.full() for ket in kets]), dims=[[2]*3, [4]])
F = U.dag()*X*U


def matter(m, n):
    m, n = float(m), float(n)
    return Z+m*ZZ+n*ZZZ-(-1.5+3*m-n)*I


def save(script, name, header, rows):
    folder = Path(script).resolve().parents[1]/'data'
    folder.mkdir(exist_ok=True)
    with (folder/(name+'.csv')).open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(header.split())
        for row in rows:
            writer.writerow([mp.nstr(x, 50) if isinstance(x, mp.mpf) else x for x in row])


def square(t, h, q, d):
    # Match the two leading coefficients of (s^2-H*s+K)^2 exactly.
    b = 4+t-h
    a = t+b+h
    c = t*b+b*h+t*h
    k = 3*t+3*b+7*h
    H = (10*q-a-4*d)/2
    K = (c+3*a*d+6*d*d-q*(20*d+k)+9*q*q-H*H)/2
    linear = t*b*h+2*c*d+3*a*d*d+4*d**3-q*(10*d*d+k*d+3*b*h)
    return linear+2*H*K, d*(d+t)*(d+b)*(d+h)-K*K, H, K


def point(t, h, q, d, s1, s2):
    return (h-2-t)/4, (h-3)/2, q, d, s1, s2


def cep(h):
    t = 3+(-3*h+mp.sqrt(9*h*h+144*h*(3-h)))/8
    return point(t, h, t/3, mp.zero, mp.zero, 2*(t-3)/3)


def solve(h, r, previous):
    if r == 0:
        return cep(h)
    def equations(t, q, d):
        a, b, H, K = square(t, h, q, d)
        return a, b, K-r*(H/(1+r))**2
    m, n, q, d = previous[:4]
    if h < mp.mpf('.25') and r == 1:
        # Continue the fourfold root in the scaled coordinates of SM II.
        from scaling import residual
        old_h = 3+2*n
        old_t = 1-4*m+2*n
        old_scale = mp.root(old_h, 4)**3
        seed = ((old_t-3)/old_scale, (q-old_t/3)/old_h, d/old_h**2, previous[-1]/old_scale)
        e = mp.root(h, 4)
        def scaled(T, J, D, Y):
            t, y = 3+T*e**3, Y*e**3
            c = residual(t, h, t/3+J*h, D*h*h, 2*y, y*y)
            return tuple(v/e**i for v, i in zip(c, (3, 4, 8, 12)))
        T, J, D, Y = mp.findroot(scaled, seed, maxsteps=50)
        t, y = 3+T*e**3, Y*e**3
        return point(t, h, t/3+J*h, D*h*h, y, y)
    t, q, d = mp.findroot(equations, (h-2-4*m, q, d), maxsteps=50)
    y = square(t, h, q, d)[2]/(1+r)
    return point(t, h, q, d, r*y, y)


def sections():
    h = mp.mpf('1.2')
    start = cep(h)
    for i in range(1, 25):
        start = solve(h, mp.mpf(i)/24, start)
    sp = [start]
    low = [start]
    for i in range(1, 281):
        u = mp.mpf(i)/280
        if i < 280:
            sp.append(solve(3-(3-h)*(1-u)**mp.mpf('1.4'), 1, sp[-1]))
        low.append(solve(h-mp.mpf('1.198')*u, 1, low[-1]))
    sp.append(cep(mp.mpf(3)))
    ca = [cep(3+2*p[1]) for p in reversed(sp)]
    mid = [ca[-1]]
    for i in range(1, 280):
        u = (1-mp.cos(mp.pi*i/280))/2
        m = ca[-1][0]+u*(start[0]-ca[-1][0])
        t = h-2-4*m
        q, d = mp.findroot(lambda q, d: square(t, h, q, d)[:2], mid[-1][2:4])
        _, _, H, K = square(t, h, q, d)
        split = mp.sqrt(H*H-4*K)
        mid.append(point(t, h, q, d, (H-split)/2, (H+split)/2))
    mid.append(start)
    return [cep(mp.zero)]+low[:0:-1]+sp, ca, mid, sp
