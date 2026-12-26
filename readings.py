"""Section 9. Logarithmic derivative of the same-side inverse criterion.

The derivative in x uses resolvent columns. A separate local search locates
a change of sign of a maximum. No global threshold is certified.
"""
from turning import Model, pi, np, rule, solve
from scipy.optimize import root

def slope(M,nodes,q,branch,x):
    B,z,Y,Q,s=M.state(q,branch,x)
    g=M.gas(Q)
    h=M.gas(q)
    ell=h.c/h.n
    a,w=rule(nodes)
    a=a*Q
    w=w*Q
    K=lambda v: 1/(pi*(1+v*v))
    # Solve for the two resolvent columns in the even and odd sectors.
    a,w=a[nodes//2:],w[nodes//2:]
    K0=K(a[:,None]-a)*w
    K1=K(a[:,None]+a)*w
    def column(sign):
        R=solve(np.eye(len(a))-K0-sign*K1,K(a-Q)+sign*K(a+Q))
        return K(s-Q)+sign*K(s+Q)+((K(s-a)+sign*K(s+a))*w)@R
    even,odd=column(1),column(-1)
    pp,pm=g.c*g.d*(even+odd)/z,g.c*g.d*(even-odd)/z
    t=h.n*h.c/(g.n*g.c)
    uk=1-((1-t)*pp+(1+t)*pm)/2
    A=pp*(1-pm)*(1+t)
    D=pm*(1-pp)*(1-t)
    Zx=z*(A+D)/(2*g.c**2*uk*(1-t*t))
    phiz=(g.c/g.n)*(A-D)/(A+D)
    Bj=ell*z-pi*Y
    R=x*z-B
    return Bj/R,x*Zx*((ell-phiz)/Bj-x/R)

def stationary(n):
    M=Model(n)
    def eqn(vals):
        q,L=vals
        def f(t):return slope(M,n,q,1,np.exp(t))[1]
        step=.001
        return [f(L),(f(L+step)-f(L-step))/(2*step)]
    result=root(eqn,[48.65,4.075],tol=2.e-8)
    q,L=result.x
    assert np.linalg.norm(result.fun)<1.e-7
    print("order, q, x, gamma_h",n,q,np.exp(L),1/M.gas(q).n)
    for t in [-.15,0.,.15]:
        print("offset, derivative",t,slope(M,n,q,1,np.exp(L+t))[1])
    for q in [48.,49.,84.73587556]:
        y,v=slope(M,n,q,1,59.)
        print("q, x, N, dlogN/dlogx",q,59.,y,v)
    return result.x

def check():
    M=Model(192)
    for q in [.12,1.,3.]:
        for side in (-1,1):
            for x in [.01,.5,2.]:
                a,v=slope(M,192,q,side,x)
                step=.0002
                def f(t):
                    y=slope(M,192,q,side,x*np.exp(t))[0]
                    return np.log(abs(y))
                np.testing.assert_allclose(v,(f(step)-f(-step))/(2*step),atol=2.e-6)
                assert v<0
    print("18 local derivatives agree with central differences")
if __name__=="__main__":
    check()
    np.testing.assert_allclose(stationary(1120),stationary(1400),rtol=4.e-6)
