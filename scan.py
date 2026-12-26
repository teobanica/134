"""Floating point checks of a sufficient local condition for particles.

Run python scan.py alongside turning.py. Requires NumPy and SciPy.
Q is the local Fermi rapidity, s = Q + h is the turning rapidity.
No interpolation or differentiation of sampled data enters the main scan.
"""
from turning import Gas, rule
from math import pi, ceil
import numpy as np
from scipy.linalg import solve
from scipy.optimize import brentq


def kernel(x):
    return 1/(pi*(1+x*x))


def kernel_prime(x):
    return -2*x/(pi*(1+x*x)**2)


def columns(g, N):
    """Solve for the two resolvent columns with the same Gauss rule as g."""
    Q, t = g.Q, g.s
    w = Q*rule(N)[1]
    L = kernel(t[:, None]-t)*w
    columns = solve(np.eye(N)-L, kernel(t[:, None]-np.array([Q, -Q])))
    weighted = w[:, None]*columns
    r = kernel(2*Q)+kernel(Q-t)@weighted[:, 1]
    return weighted, r


def evaluate(Q, h, N):
    """K, M, and related observables for an array of positive h at fixed Q."""
    g = Gas(Q, N)
    c, d = g.c, g.d
    s = Q+h
    weighted, r = columns(g, N)
    x = s[:, None]-g.s
    z = 1+pi*kernel(x)@g.a
    u = (s+pi*kernel(x)@g.b)/z
    j = g.n*u
    t = u/c
    # The arctangent difference is positive and less than pi/2.
    phase = np.arctan(h[:, None]/(1+x*(Q-g.s)))
    P = h+phase@g.a
    E = h*(Q+h/2)+phase@g.b
    B = u*P-E

    ends = np.column_stack([h, 2*Q+h])
    Rp, Rm = (kernel(ends)+kernel(x)@weighted).T
    Rps, Rms = (kernel_prime(ends)+kernel_prime(x)@weighted).T
    Us = 1-d*((c-u)*Rp+(c+u)*Rm)/z
    pp, pm = 2*c*d*Rp/z, 2*c*d*Rm/z
    # Dot denotes the Q derivative at fixed j.
    sd = 1-(1+t)*(1-pm)/Us
    zd = d*((1-sd)*Rp+(1+sd)*Rm)
    Rpd = 2*r*Rm+(sd-1)*Rps
    Rmd = 2*r*Rp+(sd+1)*Rms
    alpha = 1-4*c*r
    log_factor_d = alpha/c+2*r-zd/z
    ppd = pp*(log_factor_d+Rpd/Rp)
    pmd = pm*(log_factor_d+Rmd/Rm)
    td = -t*(1+alpha)/c

    A = pp+pm-2*pp*pm
    D = pp-pm
    Ad = ppd+pmd-2*(ppd*pm+pp*pmd)
    Dd = ppd-pmd
    # j phi_z = uc F.  Differentiate the quotient analytically.
    F = (D+t*A)/(A+t*D)
    Fd = (Dd+td*A+t*Ad-F*(Ad+td*D+t*Dd))/(A+t*D)
    K = u*(P+z*(c*F-u))/B
    Cd = c*(1-t*t)
    M = u*((alpha-1)*F+c*Fd)/Cd
    return K, M, j, Cd, z, B, u, P, g.mu


def scan(qgrid, relative_h, refinement):
    grid = []
    for Q in qgrid:
        h = (1+Q)*relative_h
        N = 2*ceil(refinement*max(64, 9*Q))
        K, M = evaluate(Q, h, N)[:2]
        s = Q+h
        scale = h*(2*Q+h)/(Q*s/(1+s)+(h*h/(1+h*h))**2)
        grid.append(scale*(K-M))
    return np.array(grid)


def crosscheck(Q, h, N=240):
    """Check -jN-K and differentiate K by moving Q at fixed j."""
    K, M, j, Cd, z, B, u, P, mu = evaluate(Q, np.array([h]), N)
    K, M, j, Cd, z, B, u, P = [v[0] for v in (K, M, j, Cd, z, B, u, P)]
    def at_horizon(q):
        g = Gas(q, N)
        return g.n*g.c-j
    q = brentq(at_horizon, Q, Q+h, xtol=2.e-14)
    gh = Gas(q, N)
    drop = mu-gh.mu+(u*u-gh.c**2)/2
    minus_jN = (gh.c**2*z-u*(u*z-P))/(B-z*drop)

    def displaced(y):
        g = Gas(y, N)
        s = brentq(lambda k: g.n*g.ev(k)[1]-j, y, Q+2*h, xtol=2.e-14)
        return evaluate(y, np.array([s-y]), N)[0][0]
    step = 0.0005*min(Q, h)
    dK = sum(w*displaced(Q+i*step) for i, w in
             [(-2, 1), (-1, -8), (1, 8), (2, -1)])/(12*step)
    return minus_jN-K, abs(1+B*dK/(z*Cd*(K-M)))


if __name__ == '__main__':
    qs = np.geomspace(.005, 50., 121)
    hs = np.geomspace(.001, 30., 151)
    coarse = scan(qs, hs, 1.)
    fine = scan(qs, hs, 1.5)
    print("grid size", fine.size)
    for name, grid in [('coarse', coarse), ('fine', fine)]:
        i, k = np.unravel_index(grid.argmin(), grid.shape)
        print(name, "min", grid.min(), "at Q, h/(1+Q)", qs[i], hs[k],
              "max", grid.max())
    print("largest absolute / relative changes",
          abs(fine-coarse).max(), abs((fine-coarse)/fine).max())
    assert np.all(fine > 0) and np.all(coarse > 0)
    checks = np.array([crosscheck(Q, h) for Q in (.05, .2, .8, 2., 5., 10.)
                       for h in (.2, .5, 1., 2., 5., 10.)])
    print("minimum -jN-K", checks[:, 0].min())
    print("largest relative derivative discrepancy", checks[:, 1].max())
    assert np.all(checks[:, 0] > 0) and checks[:, 1].max() < 1.e-5
