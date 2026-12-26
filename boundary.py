"""Classical lower boundary for Figure 5. Illustration only."""
from math import sqrt
from scipy.optimize import brentq
def drop(r):
    return (1-r*r)**2*(1+2*r*r)/(8*r**4)
def ratio(r):
    x=r**(-3)
    v=(x+sqrt(x*x+8))/4
    q=(1-r)*(1+r+r*r)/r**3
    w2=q*v*(v+1)/(2*v+1)
    return r*r*w2**1.5/(2*v*drop(r))
def lower(a,lam):
    if a==1:return 1.
    r=brentq(lambda r:ratio(r)-a,.001,1-1.e-10,xtol=1.e-15)
    target=lam*drop(r)
    p=brentq(lambda r:drop(r)-target,.0001,r)
    return ratio(p)
if __name__=="__main__":
    for i in range(101):
        a=1+i/25
        b=lower(a,4)
        if i:assert 1<b<a
        print(f"({a:.2f},{b:.7f})")
