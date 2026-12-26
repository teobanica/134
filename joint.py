from kernel import A,kernels,la,ctx
from hankel import farH
from flint import arb_poly
from functools import lru_cache

N=80
ctx.prec=120
def error(x):return A(0,abs(A(x)).upper())
def iv(a,b):return A(a).union(A(b))
class Dd:
    """Value at zero and difference quotient."""
    def __init__(s,v,r=0):
        s.v=v;s.r=r
    def __neg__(s):return Dd(-s.v,-s.r)
    def __add__(s,x):
        if isinstance(x,Dd):return Dd(s.v+x.v,s.r+x.r)
        return Dd(s.v+x,s.r)
    __radd__=__add__
    def __sub__(s,x):return s+(-x)
    def __rsub__(s,x):return -s+x
    def __mul__(s,x):
        if isinstance(x,Dd):return Dd(s.v*x.v,s.r*(x.v+eps*x.r)+s.v*x.r)
        return Dd(s.v*x,s.r*x)
    __rmul__=__mul__
    def __truediv__(s,x):
        if isinstance(x,Dd):
            v=s.v/x.v
            return Dd(v,(s.r-v*x.r)/(x.v+eps*x.r))
        return Dd(s.v/x,s.r/x)
    def __rtruediv__(s,x):return Dd(x)/s
def criterion(p,m,b,R,B,F,J,L,mb,yb):
    a=1-2*p
    pi=p-m*B
    r=pi*(1-pi)/2
    nu=1-p+m*F
    beta=nu-(1-p)*R-m*J
    t=1+m*nu
    D=1-pi+mb*r+m*nu/2
    H=(1+t)*(1-pi)/(1-pi+b*nu)
    l=L+b*B
    pir=(2-H)*l-pi*(1-pi)-2*b*B
    Dr=(-b+m*(1-2*pi)/2)*pir+r*(H*(yb-b)+m*a+m*mb*l)+b*t*(1+a)/2
    K=(b*(B-F+nu*(1-nu)/2)+r)/beta
    M=(a*b*nu+2*t*(b*B+r))/(nu*(t+1))-b*(1+a)/2+Dr/(2*D)
    return K-M
def output(p,Y,Z,A2,A1,f,T,I,C,F,J,L):
    # A2=d²f'' and A1=df' in the tail; f'' and f' on the bounded interval.
    b=-T*A1/(f*f)
    m=Y*T/(f*p)
    mb=-Z*f/(p*A1)
    yb=-T*A2/(f*A1)
    scale=p*p
    return criterion(p,m,b*step,I*f/(T*T),scale*C/T,scale*F*f/(T*T),scale*J*f*f/(T*T*T),scale*L/f,mb,yb*step)
def getker():
    fo,ge=kernels(N+3)
    c=[[x+y for x,y in zip(u,v)] for u,v in zip(fo,ge)]
    j=[[x-2*(n+1)*y for x,y in zip(u,fo[n+1])] for n,u in enumerate(c[:-1])]
    def coeff(s,k,n):
        if k==-2:return [(n+1)*x for x in s[n+1]]
        a=1
        for i in range(1,k+2):a*=n+i
        return [x/a for x in s[n]]
    return c,j,[[coeff(s,k,n) for n in range(N)] for s,k in ((c,-2),(c,-1),(c,0),(c,1),(c,2),(j,0),(j,1),(j,2),(j,-1))]
c,j,ker=getker()
# error constants for C,C',C'',J,J'
e0,e1,e2,e3,e4=map(A,('.0038','.008','.062','.0168','.118'))
def ends(H,Y):
    Hm,H0,H1,H2,H3=H[1:6]
    return [e1*H0+e2*Y*H1, e0*H0+e1*Y*H1, e0*H1, e0*H2/2,e0*H3/6,
            e3*H1, e3*H2/2, e3*H3/6, e3*H0+e4*Y*H1]
indices=[0,0,1,2,3,1,2,3,0]
def tailpol(a):
    H=farH(a)
    out=[]
    for row,k in zip(ker,indices):
        V=[];R=[A(0) for _ in range(N+2)]
        for n,(x,u,v) in enumerate(row):
            h,r=H[n+k+2]
            V.append(h*x)
            R[n]+=r*x
            hn=h+a*r
            R[n+1]+=hn*u
            R[n+2]+=a*hn*v
        out.append((arb_poly(V),arb_poly(R)))
    return H,out

def evaltail(a,y,data):
    global eps,step
    eps=a;step=A(1)
    H,pol=data
    Hfull=[v+a*d for v,d in H[:6]]
    ed=ends(Hfull,y)
    tr=error(A('.00001'))
    def piece(i):
        P,Q=pol[i]
        return Dd(P(y)+tr,Q(y)+tr+error(a*y*y*ed[i]))
    u,v,f,T,I,C,F,J,L=map(piece,range(9))
    b=[Dd(*h) for h in H[:5]]
    c0=Dd(c[0][0],y*c[0][1]+y*y*a*c[0][2]+error(a*y*y*e0))
    p=Dd(A(1)/4,-y*(la+iv('-1e-8','.00085'))/4)
    d=output(p,y,y,b[0]+y*c0*b[1]+y*y*u,b[1]+y*v,b[2]+y*f,b[3]+y*T,b[4]/2+y*I,C,F,J,L)
    return d.r
def testrange(x,y,fun,n=0):
    v=fun(iv(x,y))
    if v>0:return 1, v.lower()
    if n>=24:
        print("failed",x,y,v)
        raise ValueError()
    m=(x+y)/2
    l,p=testrange(x,m,fun,n+1)
    r,q=testrange(m,y,fun,n+1)
    return l+r,min(p,q)
def testtail(a):
    data=tailpol(a)
    n,m=testrange(A(0),A(".5"),lambda y:evaltail(a,y,data))
    assert m>A(".00009")
    print("intervals",n,"lower bound",m)
if __name__=="__main__":
    for i in range(4):testtail(iv(A(i)/500,A(i+1)/500))

