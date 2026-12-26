"""Independent checks for the sonic coefficients in Section 7."""
from turning import Model, pi, sqrt, np, rule, solve, brentq

def sonic(q,N):
    g=Model(N).gas(q)
    t,w=rule(N)
    t,w=q*t,q*w
    K=lambda v: 1/(pi*(1+v*v))
    L=K(t[:,None]-t)*w
    ends=np.array([q,-q])
    R=solve(np.eye(N)-L,K(t[:,None]-ends))
    diag,r=K(q-ends)+(K(q-t)*w)@R
    alpha=1-4*g.c*r
    kappa=4*diag/(3*sqrt(1+alpha))
    return g.d,alpha,kappa

def check():
    M=Model(256)
    print("q, d_h, alpha_h, predicted kappa, energy estimate, inverse estimate")
    last=4/(3*pi*sqrt(2))
    for q in [.5,2.,5.,10.]:
        d,alpha,k=sonic(q,256)
        assert last<k<2*pi/9*sqrt(2/3)
        last=k
        def B(D,s):return M.state(q,s,D)[0] if D else 0.
        def inverse(D,s):return brentq(lambda x:B(x,s)-d*D,0,3*D,xtol=1.e-14)
        def estimates(D):
            return np.array([(B(D,1)-B(D,-1))/d,inverse(D,-1)-inverse(D,1)])/(2*D**1.5)
        # Cancel the O(D) term in both normalized differences.
        vals=(4*estimates(.0001)-estimates(.0004))/3
        print(q,d,alpha,k,*vals)
        np.testing.assert_allclose(vals,k,rtol=3.e-6)
    # Independent check on the sign of the residue in the integral formula.
    # Test analytic normal form E=Xp+(1+bX^2)p^2, not a fit to a gas.
    b=.6
    t,w=rule(128)
    for eps in [.001,.0005,.00025]:
        A=1-4*eps*b
        X0=2*sqrt(eps/A)
        theta=pi*t/2
        im=sqrt(eps)*np.cos(theta)/(1+b*(X0*np.sin(theta))**2)
        integral=(w@(im*X0*np.cos(theta)))*pi/2
        exact=pi/(2*b)*(1-sqrt(A))
        np.testing.assert_allclose(integral,exact,rtol=2.e-11)
        assert abs((integral/pi-eps)/eps**2-b)<eps
        print("eps, estimated residue, predicted",eps,(integral/pi-eps)/eps**2,b)

if __name__=="__main__": check()

def action(q,n):
    """Signed Lieb dispersion in a smooth asymmetric barrier.

    Check suggested by the independent report. Use the parity solver of
    turning.py and analytically integrated momenta, with complex rapidity.
    """
    M=Model(192)
    j,ch=M.horizon(q)
    def drop(x):return x*x*(1+.3*x)
    def background(x):
        Q=M.state(q,np.sign(x),drop(x))[3]
        g=M.gas(Q)
        u=j/g.n
        t=Q-g.s
        A=-2*t/(1+t*t)**2
        # U_k at the edge = (1+alpha)/2.
        beta=(1+A@(g.b-g.c*g.a))/(2*g.d**2)
        return g,u,beta
    def coeff(x):
        g,u,b=background(x)
        return b*(x/(g.c-u))**3
    # Residue of beta/v^3 is the Taylor coefficient of degree two.
    points=np.cos((np.arange(16)+.5)*pi/16)*.16
    res=np.polynomial.polynomial.polyfit(points,[coeff(x) for x in points],10)[2]
    d,alpha,kappa=sonic(q,192)
    G=sqrt(1+alpha)
    vals=[]
    for eps in [.02,.01,.005]:
        def edge(side):
            f=lambda x:M.state(q,side,drop(x))[0]-eps
            return brentq(f,*sorted([side*.01,side*.4]),xtol=2.e-14)
        L,R=edge(-1),edge(1)
        mid,rad=.5*(R+L),.5*(R-L)
        t,w=rule(n)
        total=0.
        for theta,weight in zip(t*pi/2,w*pi/2):
            x=mid+rad*np.sin(theta)
            g,u,b=background(x)
            v=g.c-u
            s=g.Q+(-v+1j*sqrt(max(4*b*eps-v*v,eps*.005)))/(2*b*g.d)
            for _ in range(60):
                T=np.arctan(s-g.s)-np.arctan(g.Q-g.s)
                P=s-g.Q+T@g.a
                E=.5*(s-g.Q)*(s+g.Q)+T@g.b
                val=E-u*P+eps
                if abs(val)<1.e-14:break
                Z,U=g.ev(s)
                s-=val/(Z*(U-u))
            assert abs(val)<1.e-12 and abs(s.imag)<1
            if P.imag<0:P=P.conjugate()
            assert P.imag>0
            total+=weight*rad*np.cos(theta)*P.imag
        ratio=(total/pi-eps/G)/eps**2
        print("q, order, eps, quadratic coefficient, residue",q,n,eps,ratio,res)
        vals.append(ratio)
    assert abs(vals[2]-res)<abs(vals[1]-res)<abs(vals[0]-res)
    return vals

if __name__=="__main__":
    for q in [1.,2.]:
        np.testing.assert_allclose(action(q,32),action(q,48),atol=2.e-8)

