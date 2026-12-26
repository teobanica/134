"""Numerical illustrations for Turning points of the Lieb branches in a flowing rubidium gas.

Run python turning.py (NumPy and SciPy). No data files or network required.
These are floating point checks of a model, not experimental data or proof.
"""
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
from functools import lru_cache
import numpy as np
from scipy.special import roots_legendre
from scipy.linalg import solve
from scipy.optimize import brentq
from math import pi, sqrt
from scipy.constants import h

@lru_cache(None)
def rule(N):
    return roots_legendre(N)

class Gas:
    def __init__(self,Q,N=128):
        if N % 2:
            raise ValueError("The half-interval reduction uses an even quadrature order.")
        self.Q=Q
        t,w=rule(N)
        self.s=s=Q*t
        w=Q*w
        # Parity reduction on the half-interval.
        s=s[N//2:]
        w=w[N//2:]
        k1=(w[None,:]/pi)/(1+(s[:,None]-s[None,:])**2)
        k2=(w[None,:]/pi)/(1+(s[:,None]+s[None,:])**2)
        # Dress 1, k^2/2 (even) and k (odd) with the same integral kernel.
        Z,T=solve(np.eye(len(s))-k1-k2,np.column_stack([np.ones_like(s),.5*s**2])).T
        Y=solve(np.eye(len(s))-k1+k2,s)
        self.a=np.r_[Z[::-1]*w[::-1],Z*w]/pi
        self.b=np.r_[-Y[::-1]*w[::-1],Y*w]/pi
        self.n=np.sum(self.a)/2.
        self.d,self.c=self.ev(Q)
        # The dressed energy T-mu*Z vanishes at Q.
        self.mu=(.5*Q**2+1/(1+(Q-self.s)**2)@np.r_[T[::-1]*w[::-1],T*w]/pi)/self.d
        assert abs(self.c*self.d**2/(pi*self.n)-1)<1e-6
    def ev(self,k):
        K=1/(1+(k-self.s)**2)
        z=1+K@self.a
        y=k+K@self.b
        return z,y/z
    def B(self,u):
        Q=self.Q
        k=0. if u==0 else brentq(lambda x:self.ev(x)[1]-u,0,Q+u+10)
        # Integrate the kernel analytically before doing the quadrature.
        D=np.arctan(k-self.s)-np.arctan(Q-self.s)
        P=(k-Q)+D@self.a
        E=.5*(k-Q)*(k+Q)+D@self.b
        return np.array([u*P-E,self.ev(k)[0],P,k])

# Gas and Model use dimensionless units. Branch -1 is I, +1 is II.
class Model:
    def __init__(self,N):
        self.gas=lru_cache(1024)(lambda q: Gas(q,N))

    def horizon(self,qh):
        g=self.gas(qh)
        return g.n*g.c,g.mu+0.5*g.c**2

    def state(self,qh,branch,drop):
        j,ch=self.horizon(qh)
        def f(q):
            g=self.gas(q)
            return g.mu+0.5*(j/g.n)**2-ch-drop
        q=qh
        while f(q)<0:
            q*=0.72 if branch==-1 else 1.22
        g=self.gas(brentq(f,min(q,qh),max(q,qh),xtol=2e-14))
        u=j/g.n
        B,X,P,s=g.B(u)
        Y=(u*X-P)/(pi*g.n)
        return np.array([B,X,Y,g.Q,s])

    def from_cj(self,C,j,branch):
        qh=brentq(lambda q:self.horizon(q)[0]-j,0.001,5)
        return self.state(qh,branch,C-self.horizon(qh)[1])

    def inverse(self,a,b,d1,d2,l1=0.,l2=0.):
        """Reconstruct Q_h and S/h from energy ratios and drops in Hz.
        d1,d2 are upper endpoints, l1,l2 optional lower endpoints, in Hz.
        Brackets and quadrature precision here are designed for the sample.
        """
        if not (1<a<b and d1>l1>=0 and d2>l2>=0):
            raise ValueError('Require 1<a<b and positive drops')
        def edge(target):
            return brentq(lambda q:self.gas(q).d-target,1.e-6,9)
        qa,qb=edge(a),edge(b)
        def mean(qh,branch,x,r):
            if x==0: return self.gas(qh).d
            lo=self.state(qh,branch,r*x)[0] if r else 0.
            return (self.state(qh,branch,x)[0]-lo)/(x*(1-r))
        def solve1(qh):
            # x is D1/S. B_I(x)/x decreases from d_h to 1.
            def f(x):
                if x==0: return self.gas(qh).d-a
                return mean(qh,-1,x,l1/d1)-a
            hi=1.
            while f(hi)>0: hi*=2
            return brentq(f,0,hi,xtol=2e-12)
        def outer(qh):
            if qh==qa: return a-b
            x=solve1(qh)*d2/d1
            return mean(qh,1,x,l2/d2)-b
        qh=brentq(outer,qa,qb,xtol=2e-11)
        return np.array([qh,d1/solve1(qh)])

def check(M):
    # Central differences in C,j and D,j refer to the unshifted
    # and shifted Bernoulli coordinates respectively.
    for qh in [0.45,1.3,2.4]:
        j,ch=M.horizon(qh)
        for drop in [0.05,0.6,2.4]:
            C=ch+drop
            for sign in (-1,1):
                def gradient(z): return np.array([z[1],-pi*z[2]])
                z=M.state(qh,sign,drop)
                B,X,Y,q,s=z
                g=M.gas(q)
                assert sign*(X*Y-1)>0 and sign*(B/drop-M.gas(qh).d)>0
                assert sign*(X-B/drop)>0 and 1<X and 0<Y<1
                if sign<0: assert 0<B-drop<ch
                e=min(j,drop)*1.e-4
                xp,xm=[M.state(qh,sign,drop+v) for v in (e,-e)]
                yp,ym=[M.from_cj(C,j+v,sign) for v in (e,-e)]
                diff=np.array([xp[0]-xm[0],yp[0]-ym[0]])/(2*e)
                np.testing.assert_allclose(gradient(z),diff,rtol=3e-6,atol=2e-7)
                H=np.array([gradient(xp)-gradient(xm),gradient(yp)-gradient(ym)])/(2*e)
                np.testing.assert_allclose(H,H.T,rtol=4e-6,atol=2e-7)
                # Independent Fredholm solve for the columns R(s,+/-Q).
                t,w=rule(128)
                t,w=t*q,w*q
                K=lambda x: 1/(pi*(1+x*x))
                L=K(t[:,None]-t)*w
                endpoints=np.array([q,-q])
                R=solve(np.eye(len(t))-L,K(t[:,None]-endpoints))
                rp,rm=K(s-endpoints)+(K(s-t)*w)@R
                u=j/g.n
                Us=1-g.d*((g.c-u)*rp+(g.c+u)*rm)/X
                assert Us>0.5
                det=4*g.c**2*g.d**2*rp*rm/(g.n**2*Us*(g.c**2-u**2))
                np.testing.assert_allclose(np.linalg.det(H),det,rtol=3e-5,atol=1.e-8)
                assert sign*det>0
                assert H[0,1]+M.gas(qh).c/M.gas(qh).n*H[0,0]>0
                shifted=[]
                for v in (e,-e):
                    edge=brentq(lambda q:M.horizon(q)[0]-j-v,0.001,5)
                    shifted.append(M.state(edge,sign,drop))
                assert np.all(shifted[0][:2]>shifted[1][:2])
    print("18 state checks passed")

def examples(N):
    M=Model(N)
    qh=2.
    j,ch=M.horizon(qh)
    print("order",N,"j C_h d_h",j,ch,M.gas(qh).d)
    print("D   B_I  B_II  X_I  Y_I  X_II  Y_II")
    for x in [.125,.25,.5,1,2,4,8]:
        a=M.state(qh,-1,x)
        b=M.state(qh,1,x)
        print('%6.3f'%x,*['%.9f'%v for v in [a[0],b[0],*a[1:3],*b[1:3]]])
    a=M.state(qh,-1,1)[0]
    b=M.state(qh,1,2)[0]/2
    print("B_I/h B_II/h [Hz]",4*a,8*b)
    fit=M.inverse(a,b,4.,8.)
    np.testing.assert_allclose(fit,[2.,4.],rtol=3.e-9)
    mass=1.44316e-25
    def physical(fit):
        q,F=fit
        return sqrt(h*F/mass)*1.e6/(2*pi),2*pi*F*M.horizon(q)[0]
    print("Q_h S/h (g/h in Hz micron) (J in particles/s)",*fit,*physical(fit))
    for a0,b0 in [(round(a,4),round(b,4)),(1.01*a,b),(a,1.01*b)]:
        fit=M.inverse(a0,b0,4.,8.)
        print("input a b, output Q_h S/h g/h J",a0,b0,*fit,*physical(fit))
    # Add different constant offsets to simulated frequencies, in Hz.
    e1,e2=[4*M.state(qh,-1,x)[0]+3 for x in (.125,.25)]
    e3,e4=[4*M.state(qh,1,x)[0]-2 for x in (.25,.5)]
    a0,b0=(e2-e1)/.5,e4-e3
    fit=M.inverse(a0,b0,1.,2.,.5,1.)
    print("offset sample [Hz]",e1,e2,e3,e4)
    print("secants a b, then Q_h S/h g/h J",a0,b0,*fit,*physical(fit))
    np.testing.assert_allclose(fit,[2.,4.],rtol=3.e-9)
    return M

def truncated_rules(M):
    """Integrate both derivative differences to a finite drop, with D=y^2."""
    qh=2.
    j,ch=M.horizon(qh)
    def rest(C):
        q=brentq(lambda q:M.gas(q).mu-C,.01,8.,xtol=2e-14)
        g=M.gas(q)
        H=0.5*q*q-(np.arctan(-g.s)-np.arctan(q-g.s))@g.b
        return H,g.ev(0.)[0]
    t,w=rule(36)
    y=t+1.  # 0<y<2
    integ=np.zeros(2)
    for r,wt in zip(y,w):
        x=r*r
        z1=M.state(qh,-1,x)[1]
        z2=M.state(qh,1,x)[1]
        integ+=2*r*wt*np.array([z1-1,rest(ch+x)[1]-z2])
    expected=[M.state(qh,-1,4.)[0]-4.,
              rest(ch+4.)[0]-rest(ch)[0]-M.state(qh,1,4.)[0]]
    np.testing.assert_allclose(integ,expected,rtol=1.e-8)
    print("Sum rules truncated at 4: integrals, endpoint values",integ,expected)


def plots(M):
    print("Q_h=2. Coordinates D,B_I/D,B_II/D")
    for x in np.linspace(0,2,41)**2:
        vals=[M.state(2,sg,x)[0]/x if x else M.gas(2).d for sg in (-1,1)]
        print(' '.join("%.8f"%v for v in [x,*vals]))

if __name__=="__main__":
    examples(224)
    model=examples(320)
    check(model)
    truncated_rules(model)
    plots(model)
