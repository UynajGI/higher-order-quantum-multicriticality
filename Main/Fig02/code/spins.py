"""Three physical spins, Pauli Z = +1 on up, down as the reference."""
import numpy as np
import qutip as qt


def sites(op):
    return [qt.tensor([op if i == j else qt.qeye(2) for i in range(3)]) for j in range(3)]


Z = sites(qt.sigmaz())
X8 = sum(sites(qt.sigmax()))
P = Z[0] * Z[1] * Z[2]
I8 = qt.tensor([qt.qeye(2)] * 3)
ZZ = sum(Z[i] * Z[j] for i in range(3) for j in range(i))
beta = np.array([3 - i.bit_count() for i in range(8)])
D = qt.Qobj(np.column_stack([(beta == b) / np.sqrt(sum(beta == b)) for b in range(4)]),
            dims=[[2, 2, 2], [4]])
X = (D.dag() * X8 * D).to('csr')


def matter(m, v):
    return (sum(Z) + 3 * I8) / 2 + m * (ZZ - 3 * I8) + v * (P + I8)


def spin(m, v):
    return (D.dag() * matter(m, v) * D).to('csr')
