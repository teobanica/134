"""Section 8. Normalized barrier and its derivative at fixed Bernoulli energy."""
from turning import Model, pi, sqrt, np, brentq
from crossover import profile

def classical(theta):
    # theta is the soliton angle, from 0 to pi/2.
    t,b=np.cos(theta),np.sin(theta)
    k=t/sqrt(2+t*t)
    y=3*sqrt(3)/2*k*(1-k*k)
    la=sqrt(2/(2+t*t))*b-sqrt(2/3)*y*theta
    gp=(1-k*k)**1.5*(b**3-1.5*t*(theta-t*b))
    np.testing.assert_allclose(la,gp,atol=5.e-15)
    return y,la,sqrt(2/3)*theta

class Barrier:
    def __init__(self,q,n):
        self.M=m=Model(n)
        self.q=q
        self.g=m.gas(q)
        self.J,self.C=m.horizon(q)
        self.q0=brentq(lambda Q:m.gas(Q).mu-self.C,q,1.5*q)
        self.H=m.gas(self.q0).B(0.)[0]

    def value(self,Q):
        g=self.M.gas(Q)
        u=sqrt(max(0.,2*(self.C-g.mu))) if Q<self.q0 else 0.
        B,z,P,_=g.B(u)
        return u*g.n/self.J, B/self.H, (u*z-P)*self.J/(g.n*self.H)

    def cut(self,x):
        # x = c_*^2 times the fractional current deficit.
        delta=x/self.g.c**2
        y=1-delta
        def eq(Q):
            g=self.M.gas(Q)
            return g.mu+.5*(y*self.J/g.n)**2-self.C
        Q=brentq(eq,self.q,self.q0)
        t,b,phi=self.value(Q)
        assert abs(t-y)<2.e-10
        return b*self.H/self.g.d,delta*phi/b

def curve(q,n):
    if q is None:
        return np.array([classical(t) for t in np.linspace(pi/2,0,81)])
    M=Barrier(q,n)
    ts=np.linspace(1.,0.,61)
    return np.array([M.value(M.q+t*t*(M.q0-M.q)) for t in ts])

if __name__=="__main__":
    for q,n in [(1,144),(5,192),(30,672),(None,0)]:
        c=curve(q,n)
        if q:np.testing.assert_allclose(c,curve(q,n+96),atol=2.e-7)
        assert np.all(np.diff(c[:,0])>0) and np.all(np.diff(c[:,2])<0)
        print("q, normalized critical slope",q,c[-1,2])
        print(" ".join("(%0.7f,%0.7f)"%(y,p) for y,b,p in c))
    x=profile(-1.)[1]
    for q in [10,20,40,80]:
        A=Barrier(q,22*q)
        print("q, x, scaled height, slope",q,x,*A.cut(x))
    print("limits",profile(-1.)[2],.5/profile(-1.)[4])

