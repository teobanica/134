"""Stationary 87Rb calculations. Frequencies are ordinary Hz.
Run python3 experiment.py. This program uses no input files besides turning.py.
"""
from turning import Gas, pi, sqrt, np, brentq, h, lru_cache
from scipy.constants import hbar

m=1.44316e-25
v0=4*pi*140*5.3e-9                         # nominal g/hbar, m/s
F=m*v0*v0/h                                # S/h, Hz
k0=m*v0/hbar*1.e-6                         # inverse micrometres
ui,ci,uo,co=1.02,.25,.24,.57               # mm/s

def peak(g,u,v):
    # g is a Gas instance; v is the velocity unit in m/s.
    B,z,P,s=g.B(u*.001/v)
    return B*m*v*v/h,P*m*v/hbar*1.e-6

def bog(u,c):
    w=(u+sqrt(u*u+8*c*c))/4
    k=m*2*sqrt(w*w-c*c)*1.e-3/hbar
    return (u-w)*1.e-3*k/(2*pi),k*1.e-6

def frozen(order):
    @lru_cache(60)
    def gas(q): return Gas(q,order)
    def match(c):
        return gas(brentq(lambda q:gas(q).c-c*.001/v0, .1, 2.2*c*.001/v0+2))
    gi,go=match(ci),match(co)
    print("order",order,"units m/s, Hz, 1/um",v0,F,k0)
    for name,g,u in [("in",gi,ui),("out",go,uo)]:
        print(name,"Q, gamma, n/um, J/s, B/h, k",g.Q,1/g.n,g.n*k0,
              g.n*k0*u*1000,*peak(g,u,v0))
    j=gi.n*(ui*.001/v0)
    gh=gas(brentq(lambda q:gas(q).n*gas(q).c-j,gi.Q,go.Q))
    print("sonic Q, n, c (mm/s), d, d*S/h",gh.Q,gh.n*k0,gh.c*v0*1.e3,
          gh.d,gh.d*F)
    print("Bogoliubov and LL (Hz, 1/um)",*bog(ui,ci),*peak(gi,ui,v0))
    for u,c in [(ui-.005,ci+.005),(ui+.005,ci-.005)]:
        print("rounded inputs",u,c,"Bog and LL",*bog(u,c),*peak(match(c),u,v0))
    ch=gh.mu+.5*gh.c**2
    print("hypothetical smooth barrier at the interior current")
    for x in [.01,.1,1.]:
        def residual(q):
            g=gas(q)
            return g.mu+.5*(j/g.n)**2-ch-x/F
        vals=[]
        for lo,hi in [(gh.Q-10,gh.Q),(gh.Q,gh.Q+10)]:
            g=gas(brentq(residual,lo,hi))
            vals.append(g.B(j/g.n)[0]*F)
        print("D/h  B_I/h  tangent/h  B_II/h",x,vals[0],x*gh.d,vals[1])
        assert x<vals[0]<x*gh.d<vals[1]
    return np.array([gi.n,go.n,gh.d,*peak(gi,ui,v0),*vals])

def joint(u,c,U,C,order):
    """Treat the two fitted pairs as exact thermodynamic speeds."""
    r=u/U
    if not sqrt(r)<C/c<r: raise ValueError("outside the speed ratio range")
    @lru_cache(80)
    def gas(q): return Gas(q,order)
    def outer(q):
        return gas(brentq(lambda t:gas(t).n-r*gas(q).n,q,r*q))
    qi=brentq(lambda q:outer(q).c/gas(q).c-C/c,.02,3.)
    gi,go=gas(qi),outer(qi)
    v=c*.001/gi.c
    ni=gi.n*m*v/hbar*1.e-6
    print("four speeds",u,c,U,C)
    print("Qi Qo coupling ratio ni no J f k",qi,go.Q,v/v0,ni,ni*r,ni*1000*u,*peak(gi,u,v))
    assert abs(go.c*v*1000-C)<1.e-9
    return np.array([v/v0,ni,ni*r,ni*1000*u,*peak(gi,u,v)])

if __name__=="__main__":
    np.testing.assert_allclose(frozen(1500),frozen(1800),rtol=3.e-7)
    for row in [(ui,ci,uo,co),(1.025,.255,.235,.565),(1.015,.245,.245,.575)]:
        np.testing.assert_allclose(joint(*row,160),joint(*row,240),rtol=1.e-8)

