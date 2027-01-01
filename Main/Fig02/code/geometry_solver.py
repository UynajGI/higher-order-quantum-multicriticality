"""Exact Maxwell surfaces of the dimensionless three-qubit BO potential.

The Fig. 2 domain uses D0=0<D1,D2,D3. Coordinates are (j2,j3,kappa).
This module provides sp_surface and cusp_n for trajectory.py.

Put t=4*kappa**2, z=y/t and A=(D-E)/t. The dimensionless matrix pencil is
z**2 I + z F + diag(A). If two nonzero wells coexist, its monic determinant
in z is (z**2 - z1**2)**2 (z**2 - z2**2)**2. The pencil factors as
(z I + B).T @ (z I + B); B anticommutes with Dicke parity. To prove necessity,
take the four null vectors v_i at z_i in {+z1,-z1,+z2,-z2}. Polarizing their
null equations and the zero-slope condition gives v_i.T F v_j =
-(z_i+z_j) v_i.T v_j and v_i.T diag(A) v_j=z_i*z_j*v_i.T v_j. Any relation
between the columns of V is thus invariant under diag(z_i), which has distinct
entries; since none vanishes, V is invertible. B=-V diag(z_i) inv(V) gives
the stated factorization. Conversely, the factorization certifies the ground
energy E for every y and makes the selected wells global.

Write n=sqrt(A0/A2), ell=sqrt(A3/A1). In even/odd order (0,2 | 1,3), B has
off-diagonal blocks X,Y with X.T X=diag(A1,A3), Y.T Y=diag(A0,A2), and
X+Y.T=[[sqrt(3),0],[2,sqrt(3)]]. The determinants of the two orthogonal
factors must have equal signs (product of z_i positive); both-negative gives
tr(XY)<0. The positive orientation yields P=sqrt(3)*(1-n)/(1-n*ell),
R=sqrt(3)*(1-ell)/(1-n*ell), S=2*n/(n-ell), W=2*ell/(n-ell), and
X=[[P,-ell*S],[S,ell*P]], Y=[[n*R,-W],[n*W,R]]. U=P**2+S**2, V=R**2+W**2,
A=(n**2*V,U,V,ell**2*U); H=tr(XY), Q=det(XY). The positive squared
roots z1**2,z2**2 have sum H, product Q. The fixed identity D2+D3-D1=4 sets
t=4/[(1-n**2)*V+(ell**2-1)*U]. H>=2*sqrt(Q) is the Maxwell set, equality
with Q>0 is its critical edge. For the open D0 domain, n<1, H>0 gives ell<1,
and D3=3*t*(ell-n)*(ell+n-2*n*ell)/(1-n*ell)**2 gives n<ell. Singular ratios
n=ell or n*ell=1 cannot satisfy the four equations for X+Y.T at Q>0.

At fixed 0<ell<1, n runs continuously from the CEP at zero to cusp_n(ell).
Uniqueness follows upon dividing H>=2*sqrt(Q) by 2*sqrt(n*ell)*P*R. The
left side (ell+n)/(2*sqrt(n*ell)) strictly decreases. The right side is
sqrt((1+x*x)*(1+w*w)) + (1+n*ell)*x*w/(2*sqrt(n*ell)), with x=abs(S/P),
w=abs(W/R). Both x/n and w strictly increase, so the right side increases.
The cusp is a fourth-order minimum in y at nonzero y (a fourth root of the
determinant in z**2). Finite CEPs have E=0 and a zero-displacement well;
ell=0 and 1 yield the respective D3=0 and phi8 limiting points. Near ell=1,
n_cusp~3*(1-ell)**2/16. Near ell=0, n_cusp~3*ell**2/4. The D3=0 endpoint
has degenerate zero-field matter levels. Although its determinant is s**4,
its BO potential starts at y**6/12. At phi8 the BO potential starts at y**8/36.

Projection onto (j2,j3) is one-to-one. To see this set alpha=n/(1-n),
beta=ell/(1-ell), z=1/(1+alpha+beta), L=4*alpha*beta/(beta-alpha)**2,
d=(1+z)*L+z*(2-3*z+3*z*z). Rational substitution gives
D3=6*z*(1-z)**2/d and j2**2=(1+L)*(L+2*z+3*z*z)**2/(4*d*d), j2<0.
H>=2*sqrt(Q) implies S*W*(1+n*ell)<=P*R*(sqrt(ell)-sqrt(n))**2, hence
L/z=S*W*(1-n*ell)<=3*ell*(1-ell)<=3/4. For fixed 0<D3<3,
L/z=(6/D3-3)*(1-z)**2/(1+z)+(1-3*z)/(1+z) strictly decreases in z.
The Jacobian det d(j2**2,D3)/d(L,z) has the opposite sign to
(5*z-1)*L**2 + (2*z**3-10*z**2)*L + z**2*(9*z**3+3*z**2-12*z-12).
The last bracket is <=-12, the middle term is <=0, and the first is
<=4*(3*z/4)**2, giving a positive Jacobian for 0<=L/z<=3/4. Since
D3 decreases with L, j2**2 increases with z at fixed D3 throughout the
interval containing every candidate. Two parameter pairs cannot map to the
same (j2,j3). The CEP's fold as a function of j2 is a projection on one axis.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import brentq


@dataclass
class SurfacePoint:
    j2: np.ndarray
    j3: np.ndarray
    kappa: np.ndarray
    energy: np.ndarray
    y_small: np.ndarray
    y_large: np.ndarray
    H: np.ndarray
    Q: np.ndarray

    @property
    def xyz(self):
        return np.stack(np.broadcast_arrays(self.j2, self.j3, self.kappa), axis=-1)


def _factors(n, ell):
    n, ell = np.broadcast_arrays(np.asarray(n, dtype=float), np.asarray(ell, dtype=float))
    p = np.sqrt(3.0) * (1 - n) / (1 - n * ell)
    r = np.sqrt(3.0) * (1 - ell) / (1 - n * ell)
    # Along the physical surface n/ell tends to zero at the ell=0 endpoint.
    s = np.divide(2 * n, n - ell, out=np.zeros_like(n), where=n != ell)
    w = np.divide(2 * ell, n - ell, out=np.full_like(ell, -2), where=n != ell)
    u = p * p + s * s
    v = r * r + w * w
    h = (n + ell) * p * r - (1 + n * ell) * s * w
    q = n * ell * u * v
    return u, v, h, q


def cusp_n(ell):
    """Unique cusp parameter n at scalar ell in [0,1]. Both endpoints have n=0."""
    if not 0 <= ell <= 1:
        raise ValueError('ell must lie in [0,1]')
    if ell == 0 or ell == 1:
        return 0.0

    def residual(n):
        _, _, h, q = _factors(n, ell)
        return h - 2 * np.sqrt(q)

    return brentq(residual, 0.0, ell / 2, xtol=np.nextafter(0.0, 1.0), rtol=1e-15)


def sp_surface(n, ell):
    """Vectorized SP sheet (two distinct positive radii for 0<n<cusp_n(ell)).

    Broadcasting follows NumPy. At n=0 returns the CEP. At n=cusp_n returns
    the merged wells. The caller supplies valid 0<=ell<=1, 0<=n<=cusp_n.
    """
    n, ell = np.broadcast_arrays(np.asarray(n, dtype=float), np.asarray(ell, dtype=float))
    u, v, h, q = _factors(n, ell)
    t = 4 / ((1 - n * n) * v - (1 - ell * ell) * u)
    energy = -t * n * n * v
    j2 = (2 - t * (1 - n * n) * v) / 4
    j3 = (t * ell * ell * u + energy - 3) / 2
    # The rational CEP expressions retain relative precision up to phi8.
    cep_denom = 2 - 3 * ell + 3 * ell * ell
    t = np.where(n == 0, 2 / cep_denom, t)
    j2 = np.where(n == 0, (3 * ell - 5) / (2 * cep_denom), j2)
    j3 = np.where(n == 0, -3 * (1 - ell) * (2 - ell) / (2 * cep_denom), j3)
    # Factored discriminant stays well-conditioned near the cusp. Clamp errors
    # of order machine epsilon to zero so its two returned wells agree exactly.
    two_root_q = 2 * np.sqrt(q)
    difference = h - two_root_q
    difference = np.where(np.abs(difference) <= 1.5e-14 * (h + two_root_q), 0, difference)
    discriminant = np.maximum(difference * (h + two_root_q), 0)
    z2_large = (h + np.sqrt(discriminant)) / 2
    z2_small = np.divide(q, z2_large, out=np.zeros_like(h), where=z2_large > 0)
    return SurfacePoint(j2, j3, np.sqrt(t) / 2, energy, t * np.sqrt(z2_small),
                        t * np.sqrt(z2_large), h, q)


