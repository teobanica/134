from flint import arb as A,arb_series,ctx
from math import factorial as fact
from functools import lru_cache

sigma=1/(2*A.pi())
@lru_cache(None)
def tables():
    with ctx.workprec(165):
        ctx.cap=12
        # Reciprocal gamma coefficients up to order 11.
        z=arb_series([0,1])
        base=((1+z).lgamma()*(-1)-A.const_euler()*z).exp()
        Q={k:(A(k)+A('.5')-z).rgamma() for k in range(-13,85)}
        rows=[]
        for k in range(-2,85):
            g=fact(max(0,k))*A.pi().sqrt()
            v=[g*sum(Q[k-j][i]*base[j-i] for i in range(j+1))*sigma**j for j in range(12)]
            r=A(max(1,k))
            e=r.exp()*r**(12-k)*r.sqrt()
            e+=fact(14) if k<=12 else (-r).exp()*r**(11-k)*r.sqrt()
            w=(g*250*e*(2*sigma)**12).upper()
            rows.append((v,w))
        return rows

def farH(a):
    # a = 1/l; return leading term and divided difference
    out=[]
    for v,w in tables():
        b=A(0)
        for x in reversed(v[1:]):b=x+b*a
        # The bound is for the complete divided difference. Add it once,
        # after Horner evaluation, including the independent cut error.
        radius=(w*a.abs_upper()**11+A('1e-36')).upper()
        b+=A(0,radius)
        assert b.rad() >= radius
        out.append((v[0],b))
    return out

if __name__=="__main__":
    ctx.prec=120
    for i,(x,y) in enumerate(farH(1/A(125))):
        if i<10 or i%10==0:print(i-2,x,y)

