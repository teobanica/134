"""Check the first correction in the particle inverse problem.

The three columns test the energy in the overlap, its current sensitivity
in the overlap, and the same sensitivity at a fixed scaled drop. All are
divided by their predicted first-order terms, so their limits are one.
"""
from turning import Model, sqrt, pi
a = 1/(4*pi)


def classical(r):
    v = (r**-3+sqrt(r**-6+8))/4
    beta = 2*r**2*(v**2-1)**1.5/v
    coeff = 8*a/9*(1-r/v**2)/(1-1/(r*v))
    return beta, coeff


def state(m, q, x):
    j, _ = m.horizon(q)
    B, z, Y, _, _ = m.state(q, -1, x)
    return B, (m.gas(q).c**2*z-pi*j*Y)/(B-x*z)


def ratios(q, N):
    from scipy.optimize import brentq
    m = Model(N)
    j, _ = m.horizon(q)
    L = j**(1/3)
    X = sqrt(L)
    x = 1.5*X**2
    r = brentq(lambda r:r*r+.5/r**4-1.5-x/L**2, 0.1, 1.)
    B, val = state(m, q, x)
    energy = (L**2*classical(r)[0]-B)/(6*a*sqrt(L*X))
    overlap = X*(val-2/3)/(4*a)
    r = 0.7
    _, val = state(m, q, L**2*(r*r+.5/r**4-1.5))
    bulk = L*(val-2/3)/classical(r)[1]
    return energy, overlap, bulk


if __name__ == '__main__':
    print("q   order  energy     overlap    bulk")
    for q in (10, 20, 40, 80):
        coarse = ratios(q, 18*q)
        fine = ratios(q, 22*q)
        print(f"{q:2d}  {22*q:4d}", *(f"{v:10.7f}" for v in fine))
        print("  absolute differences", *(f"{abs(x-y):.2e}" for x,y in zip(coarse,fine)))
        assert all(min(x,y) > 0 and abs(x-y) < 1.e-5 for x,y in zip(coarse,fine))

