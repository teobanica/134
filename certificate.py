"""Interval certificate for the local inequality. All units dimensionless.
Companion to Turning points of the Lieb branches in a flowing rubidium gas.
Requires python-flint, NumPy and SciPy. Floating point solves are guesses only.
"""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[key]='1'

from flint import arb as A, arb_mat as Mat, ctx, fmpq
import numpy as np
from scipy.linalg import lu_factor,lu_solve
from functools import lru_cache
import math, sys, tempfile
ctx.prec=232
pi=A.pi()
unit=A(1)
N=100
H=128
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
        if all(abs(t)<unit/10**57 for t in rem.entries()):
            return X
        X=(X+Mat(lu_solve(lu,fp(rem)).tolist())).mid()
    raise AssertionError("insufficient precision")

def solve(q):
    n=2*math.ceil(48*(1+float(q)))
    # Bound on the error for each quadrature, before inversion.
    r=(A('0.875')/q).asinh().exp()
    assert 8*q*10**10/((r-1)*r**(2*n-1)) < unit/10**57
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

def points(q,hh):
    """Compute d, W(Q), r and z, W, P, E, R+, R-, R+', R-' at the exterior points."""
    x,u,v,r,l=solve(q)
    dx=[1/(1+t*t) for t in x]
    err=eps(49)
    d=1+sum(b*t for b,t in zip(u,dx))+err
    a=q+sum(b*t for b,t in zip(v,dx))+err
    m=1/(pi*(1+4*q*q))+sum(b*t for b,t in zip(l,dx))+err
    data=[]
    for h in hh:
        z=A(1);w=q+h;p=h;e=h*(q+h/2)
        rp=1/(pi*(1+h*h))
        rm=1/(pi*(1+(h+2*q)**2))
        dr=-2*pi*h*rp*rp
        dl=-2*pi*(h+2*q)*rm*rm
        for g,b,c,i,j in zip(x,u,v,r,l):
            y=g+h
            t=1/(1+y*y)
            t1=-2*y*t*t
            T=(h/(1+g*y)).atan()
            z+=t*b;w+=t*c;p+=T*b;e+=T*c
            rp+=t*i;rm+=t*j;dr+=t1*i;dl+=t1*j
        data.append([a+err for a in (z,w,p,e,rp,rm,dr,dl)])
    return (d,a,m),data


from pathlib import Path
import json
from multiprocessing import Pool
root=None

def directory(name):
    global root
    root=Path(name)

def panels(e0,e1):
    return [(0,2.**e0)]+[(2.**i,2.**(i+1)) for i in range(e0,e1)]
qs=panels(-3,4)
hs=panels(-2,7)+[(0,1)]
@lru_cache(None)
def nodes(pair,n=N):
    x,y=map(A,pair)
    return [(x+y+(y-x)*A.cos_pi_fmpq(fmpq(2*i+1,2*n)))/2 for i in range(n)]

def record(t):
    k,i=t
    q=nodes(qs[k])[i]
    hh=[v for p in hs[:-1] for v in nodes(p)]
    hv=nodes(hs[-1])
    v,g=points(q,hh+[H/y for y in hv])
    for y,row in zip(hv,g[-N:]):
        row[1]*=y;row[2]*=y;row[3]*=y*y
    prec=49 if k==0 else 47
    def store(x):
        a=int((x.mid()*10**prec).mid().floor().unique_fmpz())
        assert abs(x-A(a)/10**prec)<unit/10**(prec-1)
        return a
    data=[[store(x) for x in v],[[store(x) for x in row] for row in g]]
    with (root/f"{k}-{i}").open("w") as fd:
        json.dump(data,fd)



D=224
@lru_cache(None)
def cmat(m,n):
    # m frequencies on n Chebyshev points, orthonormal rows
    return Mat.dct(n) if m==n else Mat([list(row) for row in Mat.dct(n).tolist()[:m]])
@lru_cache(None)
def extend():
    return (cmat(N,D).transpose()*cmat(N,N))*(A(D)/N).sqrt()

def functional(q,h,d,b,r,z,w,p,e,R,S,R1,S1,corner):
    C=b*z
    U=d*w
    Z=z*z+(U-C)*R-(U+C)*S
    f=z*(R+S)-4*b*R*S
    V=C*(R+S)-4*b*b*R*S+U*(R-S)
    T=C*z*(R-S)+U*f
    # dot operator is b*Z*d/dQ along j
    dr=2*b*r*Z*S-(C+U)*(z-2*b*S)*R1
    ds=2*b*r*Z*R+(C-U)*(z-2*b*R)*S1
    db=(d-2*b*r)*b*Z
    dz=d*z*V
    dc=z*db+b*dz
    du=U*(2*r*b*Z+d*V-d*Z)
    df=dz*(R+S)+z*(dr+ds)-4*db*R*S-4*b*(dr*S+R*ds)
    dv=dc*(R+S)+C*(dr+ds)-8*b*db*R*S-4*b*b*(dr*S+R*ds)+du*(R-S)+U*(dr-ds)
    dt=(dc*z+C*dz)*(R-S)+C*z*(dr-ds)+du*f+U*df
    y=(U*U-C*C)*(d*(p-w)*V+b*T)*V*Z
    y-=b*d*(w*p-z*e)*((4*b*r*Z+d*V)*T*V-dt*V+T*dv)
    y*=(1+h)**5/(q*q*h*h)
    if corner:
        y=(y-8*h**3*(1+h)**5/(pi*pi*(1+h*h)**4))/q
    return y

def calculate(k,l):
    dct=extend()
    pr=[]
    G=[]
    for i in range(N):
        with (root/f"{k}-{i}").open("r") as fd:
            p,y=json.load(fd)
        pr.append(p)
        G.append(y[l*N:(l+1)*N])
    ep=eps(40)
    prec=49 if k==0 else 47
    def extend1(a):
        return dct*Mat(a)/A(10**prec)
    b0=[[v+ep for v in row] for row in extend1(pr).tolist()]
    values=[]
    for j in range(8):
        if l==len(hs)-1 and j>=4:
            # Extrapolate the rescaled exterior columns, regular at u=0.
            p=2 if j<6 else 3
            scale=[t**p for t in nodes(hs[l])]
            g=Mat([[(A(v[j])/10**prec+eps(prec-1))/y for v,y in zip(row,scale)] for row in G])
            values.append((dct*g*dct.transpose()).tolist())
        else:
            values.append((extend1([[v[j] for v in row] for row in G])*dct.transpose()).tolist())
    out=[]
    for i,q in enumerate(nodes(qs[k],D)):
        row=[]
        for j,h in enumerate(nodes(hs[l],D)):
            v=[g[i][j]+ep for g in values]
            if l==len(hs)-1:
                v[1]/=h;v[2]/=h;v[3]/=h*h
                v[4]*=h*h;v[5]*=h*h;v[6]*=h*h*h;v[7]*=h*h*h
                h=H/h
            row.append(functional(q,h,*b0[i],*v,k==l==0))
        out.append(row)
    return out

def margin(out,floor_string):
    low=min(t.lower() for row in out for t in row)
    high=max(t.upper() for row in out for t in row)
    C=cmat(D,D)
    a=C*Mat(out)*C.transpose()
    bound=sum(abs(t)*(i*i+j*j) for i,row in enumerate(a.tolist()) for j,t in enumerate(row))*2/D
    loss=bound*pi*pi/(8*D*D)
    # The paper proves that the remaining continuous interpolation error
    # is below 10^-10. Check the per-row lower bounds stated there.
    assert low-loss > A(floor_string)+unit/10**10,(low,high,loss)
    return [float(v) for v in [low,high,loss,low-loss]]


bounds=['0.030','0.085','0.278','1.39','12.6','132','1066','11217']

def verify(pair):
    k,l=pair
    return (k,l,*margin(calculate(k,l),bounds[k]))


def main():
    if not __debug__:
        raise RuntimeError("Run Python without -O. The checks use assertions.")
    jobs=int(sys.argv[1]) if len(sys.argv)>1 else 2
    if jobs<1:
        raise ValueError("The worker count must be positive.")
    b=points(A(16),[])[0][1]
    h=b*b/pi
    assert A('599.0976')<h<A('599.0977')
    print("sonic current at Q=16",h,flush=True)
    with tempfile.TemporaryDirectory() as name:
        with Pool(jobs,initializer=directory,initargs=(name,)) as pool:
            for k in range(len(qs)):
                list(pool.imap_unordered(record,[(k,i) for i in range(N)]))
                print("validated samples for Q in",qs[k],flush=True)
            print("Q-panel, h-panel, sample lower/upper, angular loss, lower less loss")
            table=pool.map(verify,[(k,l) for k in range(len(qs)) for l in range(len(hs))])
            for row in table:
                print(*row)
            assert len(table)==88
            print("All 88 boxes verified. Strict lower bounds by Q-panel:",*bounds)

if __name__=="__main__":
    main()
