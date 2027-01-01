"""Normalized stationary-potential integral (Letter 12–13) and asymptotic prefactor."""
import csv
from math import gamma, exp
from pathlib import Path
from scipy.integrate import quad
from joint import matter, qt


def moments(p, eta):
    d,s,g = matter(p)
    c = 3/d[1,1].real
    def weight(x):
        phi = (d+x*(s+s.dag())).eigenenergies()[0]+c*x*x
        return exp(-4*eta*phi/1.25)
    args = dict(epsabs=1e-13,epsrel=1e-11)
    z = quad(weight,0,float('inf'),**args)[0]
    second = quad(lambda x:x*x*weight(x),0,float('inf'),**args)[0]/z
    alpha = {4:3,6:32/21,8:1/36}[p]
    amp = c*gamma(3/p)/gamma(1/p)*(1.25/(4*alpha))**(2/p)
    return p, eta, g, alpha, 2*z, second, c*eta*second, 1-2/p, amp, qt.__version__


if __name__ == '__main__':
    dest = Path(__file__).resolve().parent.parent/'data'/'stationary_integrals.csv'
    with dest.open('w',newline='') as out:
        writer = csv.writer(out)
        writer.writerow('phi eta gamma_b alpha Z x2 integral_photons exponent amplitude qutip'.split())
        for p in (4,6,8):
            for j in range(7 if p==8 else 4):
                writer.writerow(moments(p,128*2**j))
