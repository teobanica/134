"""Effective opposite-endpoint bounds for 2Q >= 32.
Requires python-flint, NumPy, SciPy. Floating point data are trial
solutions only. Run with assertions enabled.
"""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[key]='1'

from flint import arb as A, arb_mat as Mat, ctx, acb
import numpy as np
from scipy.linalg import lu_factor,lu_solve
from functools import lru_cache
import math
from math import factorial
ctx.prec=232
pi=A.pi()
unit=A(1)
def eps(k):
    return A(0,unit/10**k)

@lru_cache(None)
def rule(n):
    return list(zip(*(A.legendre_p_root(n,i,weight=True) for i in range(n//2))))

def guess(M,Y):
    """Return a trial solution with a certified discrete residual."""
    def fp(X):
        return np.array([[float(x) for x in row] for row in X.tolist()])
    lu=lu_factor(fp(M))
    X=Mat(lu_solve(lu,fp(Y)).tolist())
    for i in range(5):
        rem=Y-M*X
        if all(abs(t)<unit/10**30 for t in rem.entries()):
            return X
        X=(X+Mat(lu_solve(lu,fp(rem)).tolist())).mid()
    raise AssertionError("insufficient precision")

def solve(q):
    n=2*math.ceil(30*(1+float(q)))
    # Bound on the error for each quadrature, before inversion.
    r=(A('0.875')/q).asinh().exp()
    assert 8*q*10**10/((r-1)*r**(2*n-1)) < unit/10**30
    t,w=rule(n)
    t=[q*x for x in t]
    w=[q*x/pi for x in w]
    size=n//2
    Id=Mat(size,size)
    for i in range(size):
        Id[i,i]=1
    L=Mat([[b/(1+(x-y)*(x-y)) for b,y in zip(w,t)] for x in t])
    R=Mat([[b/(1+(x+y)*(x+y)) for b,y in zip(w,t)] for x in t])
    E=Id-L-R
    O=Id-L+R
    assert all(sum(a)>A('0.005') for a in E.tolist())
    a=[1/(pi*(1+(q-x)**2)) for x in t]
    b=[1/(pi*(1+(q+x)**2)) for x in t]
    X=guess(E,Mat([[1,u+v] for u,v in zip(a,b)]))
    Y=guess(O,Mat([[x,u-v] for x,u,v in zip(t,a,b)]))
    z=[X[i,0] for i in range(size)]
    y=[Y[i,0] for i in range(size)]
    r=[(X[i,1]+Y[i,1])/2 for i in range(size)]
    l=[(X[i,1]-Y[i,1])/2 for i in range(size)]
    def full(a,b,sg=1):
        return [v*u for v,u in zip(w,a)]+[v*u*sg for v,u in zip(w,b)]
    return [q-x for x in t]+[q+x for x in t], full(z,z), full(y,y,-1), full(r,l), full(l,r)

def sample(length):
    q=A(length)/2
    assert 16<=q<=40
    x,u,v,pr,pl=solve(q)
    dx=[1/(1+t*t) for t in x]
    err=eps(22)
    d=1+sum(b*t for b,t in zip(u,dx))+err
    b=q+sum(b*t for b,t in zip(v,dx))+err
    r=1/(pi*(1+4*q*q))+sum(b*t for b,t in zip(pl,dx))+err
    rr=1/pi+sum(b*t for b,t in zip(pr,dx))+err
    dr=-4*q/(pi*(1+4*q*q)**2)-2*sum(b*y*t*t for b,y,t in zip(pl,x,dx))+err
    D=1/(2*r)
    if length==32:
        assert A('33.8319')<D<A('33.8320')
        DE=D*(D-4*b/d-1/pi)
        assert A('.2074')<DE<A('.2075')
        print('D, DE at 32',D,DE,flush=True)
    t=-2*(dr+r*rr)-(2*r)**2-(2*r)**3/pi
    print('L, T',length,t,flush=True)
    return t

lam=1/pi
d1=lam*(A.const_euler()-1-(2*pi).log())
a=A('1.2')
rho=2*lam
bound=A('4.5')
K=36
lengths=[32,36,40,44,48,56,64,72,80]

def moment(l,k):
    lo=unit/10**12
    def integrand(t,analytic):
        return t**(k+1)*(t*(lam*t.log(analytic=analytic)+d1-l)).exp()
    return acb.integral(integrand,lo,a,abs_tol=1e-56).real+A(0,lo**(k+2))

def omitted(l):
    return (100*(-2*A(l)).exp()+6*(-a*l).exp())/l

def calibrate():
    rhs=[]; X=[]; Y=[]
    for l in lengths:
        v=sample(l)
        tail=bound*moment(l,K+1)*rho**(K+1)/(1-rho*a)
        rhs.append([v+A(0,omitted(l)+tail)])
        X.append([moment(l,k) for k in range(2,11)])
        Y.append([moment(l,k) for k in range(11,K+1)])
    I=Mat(X).inv()
    b=I*Mat(rhs)
    Y=I*Mat(Y)
    coeff=[]
    for i,row in enumerate(Y.tolist()):
        radius=bound*sum(abs(t)*rho**k for k,t in enumerate(row,11))
        m=b[i,0]+A(0,radius)
        print('coefficient',i+2,m.lower(),m.upper())
        coeff.append(m)
    assert abs(coeff[0])<A('8e-9')
    assert A('-.009286')<coeff[1]<A('-.009283')
    return coeff

def main():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    coeff=calibrate()
    majorants=[abs(t) for t in coeff[2:]]
    majorants.extend(bound*rho**k for k in range(11,K+1))
    majorants.append(bound*rho**(K+1)/(1-rho*a))
    for j in [0,1]:
        extra=omitted(32)*32**(5+j)
        error=extra+sum(M*factorial(k+1+j)/32**(k-3)
                        for k,M in enumerate(majorants,4))
        print('scaled remainder',j,error.upper())
        assert error<A(['.011','.086'][j])
    print('endpoint certificate passed')

if __name__=='__main__':
    main()
