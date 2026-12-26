"""Rigorous normalized H jets. hdata(x) returns [H'',H',H,k!H_k/x^k for k=1..84].
The panels are generated on the first call. Startup precision 196 bits.
Call build() before forking worker processes to amortize the startup cost."""
from flint import arb as A, arb_mat, arb_poly, ctx
from math import comb
from bisect import bisect_right

NJ=44
K=84
ND=27
def err(x): return A(0,x)
def exp2(k): return A((1,k))
def taylor0():
    # H' h = -k*H where k(y)=chi'(y).
    # If H(h)=sum_i a_i h^i/i!, i a_i= -sum_{j=0}^{i-1} k^{(j)}(0)a_{i-1-j}.
    n=380
    c=[A(1)]
    f=[A.fac_ui(i) for i in range(n+1)]
    k=[(2*A.pi())**j*A.bernoulli(j+1)/(j+1) for j in range(1,n,2)]
    # chi=(coth(pi y)-1/(pi y))/2, chi_j^{(j)}(0)=(2*pi)^j B_{j+1}/(j+1)
    for i in range(1,n+1):
        c.append(-sum((k[j]*c[i-1-2*j] for j in range((i+1)//2)),A(0))/i)
    c=[c[i]/f[i] for i in range(n+1)]
    result=[c[:NJ+1]]
    for m in (1,2,3):
        x=A(m)/8
        # omitted tail <= sum_{i>n} (i+1) binom(i,j) x^(i-j), ratio <1/2
        out=[]
        for j in range(NJ+1):
            t=A(0)
            for i in range(n,j-1,-1):t=t*x+c[i]*comb(i,j)
            out.append(t+err(2*(n+2)*comb(n+1,j)*x**(n+1-j)))
        result.append(out)
    return result

def gauss():
    # After including the 1/pi, e^B=Gamma(1+b) exp(b(1-log b))/sqrt(t), b=t/(2*pi).
    pi=A.pi()
    nodes=[A.legendre_p_root(84,i,weight=True) for i in range(84)]
    def val(t):
        b=t/(2*pi)
        return (1+b).gamma()*(b*(1-b.log())).exp()*t.sinc()/pi
    # t=z^4 to 1/256; omitted z in [0,2^-72] contributes <2^-140.
    for j in range(-72,-2):
        a=exp2(j)
        for x,w in nodes:
            z=a*(3+x)/2;t=z**4
            yield t,2*a*w*z*val(t)
    a=exp2(-8)
    while a<1024:
        for x,w in nodes:
            t=a*(17+x)/16
            yield t,w*a*val(t)/(16*t.sqrt())
        a=a*9/8

def laplace(X):
    # At .5<=x<=256, return (-s)^n/n! int t^n e^{-xt} dH(t), s=max(1,x).
    z=arb_mat(len(X),NJ+1)
    def acc(p):
        nonlocal z
        m=[]
        for t,w in p:
            a=[w]
            for j in range(NJ):a.append(a[-1]*t)
            m.append(a)
        z+=arb_mat([[(-x*t).exp() for t,w in p] for x in X])*arb_mat(m)
    P=[]
    for u in gauss():
        P.append(u)
        if len(P)==512: acc(P); P=[]
    if P:acc(P)
    pad=err(exp2(-134))
    return [[z[i,j]*(-max(x,A(1)))**j/A.fac_ui(j)+pad for j in range(NJ+1)] for i,x in enumerate(X)]

def series(x,s,c,u):
    # Normalized Taylor c_j = s^j H^(j)(x)/j!.
    dp=[[(i+2)*(i+1)*c[i+2]/s**2 for i in range(ND+1)],[(i+1)*c[i+1]/s for i in range(ND+1)],c[:ND+1]]
    for k in range(1,K+1):
        if x==0: d=[v/comb(k+i,i) for i,v in enumerate(dp[2])]
        else:
            d=[u[k]]
            for i in range(ND): d.append((s/x)*(k*dp[-1][i]-(k+i)*d[i])/(i+1))
        dp.append(d)
    return [arb_poly(a) for a in dp]
def step(x,s,c,u):
    # Center x -> x+s/8; propagate old primitives by a positive binomial sum.
    q=x/(x+s/8)
    p=s/(8*x+s)
    P=[p**j for j in range(K+1)]
    Q=[q**j for j in range(K+1)]
    out=[None]
    for k in range(1,K+1):
        val=A(0)
        for i in range(NJ,-1,-1):val=val/8+c[i]/comb(k+i,i)
        val+=err(2*(NJ+2)*exp2(-3*(NJ+1)))
        out.append(P[k]*val+sum((comb(k,j)*P[k-j]*Q[j]*u[j] for j in range(1,k+1)),A(0)))
    return out

_cache=None
def build():
    global _cache
    if _cache is None:
        with ctx.workprec(196):
            x=[A(i)/8 for i in range(9)]
            while x[-1]<144:x.append(x[-1]*9/8)
            # All dyadic gridpoints in this range are exact in this precision.
            C=taylor0()+laplace(x[4:])
            p=[]
            u=[A(1)]*(K+1)
            for xx,c in zip(x,C):
                s=max(A(1),xx)
                p.append(series(xx,s,c,u))
                u=step(xx,s,c,u)
            _cache=(x,p,[float(xx) for xx in x])
    return _cache

def hdata(h):
    x,p,mid=build()
    h=A(h)
    j=max(0,min(len(x)-1,bisect_right(mid,float(h.mid()))-1))
    v=(h-x[j])/max(x[j],A(1))
    # |H^{(n)}(t)|/n! <= (n+1)/(1+t^2)^(n/2), by the integral against J, H(t)<=1.
    # Integrate at t=theta x for the normalized primitives and use s theta /sqrt(1+(theta x)^2)<=1.
    q=abs(v).abs_upper()
    if not q < A(1)/2:
        # Valid broad range on [0,infty)
        return [err(6),err(2)]+[A('0.5','0.5')]*(K+1)
    e=q**(ND+1)*2  # valid for q<=1/4, see next line
    if not q < A(1)/4:e*=2
    er=err(e*(ND+2))
    ans=[a(v)+er for a in p[j]]
    ans[0]+=err(e*(ND+4)**3)
    ans[1]+=err(e*(ND+3)**2)
    return ans
if __name__=='__main__':
    from time import time
    ctx.prec=100
    a=time()
    build();print('build',time()-a)
    for i in [0,.001,.1,.125,.25,.375,.5,.75,1,1.05,1.123,2,8,16,128]:
        v=hdata(A(i)); print(i,v[:3],v[3],v[-1],float(max(float(t.rad()) for t in v)))
    a=time()
    for i in range(1000):hdata(A(i)/10)
    print('eval1k',time()-a)
