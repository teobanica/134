"""Interval certificate for n/s^2 <= 9/100, Q >= 16.
Run alongside endpoint.py, with assertions enabled.
All interval operations use Arb. NumPy object arrays carry linear forms.
"""
from endpoint import A, ctx, pi, solve, eps
from functools import lru_cache
from math import comb
import numpy as np


def I(a,b):
    return A(str(a)).union(A(str(b)))


# Sound law on the interval used by the Volterra series.
def anchor(q):
    x,u,v,pr,pl=solve(q)
    dx=[1/(1+t*t) for t in x]
    z=1+sum(b*t for b,t in zip(u,dx))+eps(22)
    w=q+sum(b*t for b,t in zip(v,dx))+eps(22)
    r=1/(pi*(1+4*q*q))+sum(b*t for b,t in zip(pl,dx))+eps(22)
    n=w*z/pi
    c=w/z
    return n,1/(2*pi*n.sqrt()),c*c/n,1-8*c*r


def calibrate():
    nodes=[.0625,.125,.25,.5,.75,1,1.5,2,3,4,5,6,7,8,10,12,14,16]
    data=[anchor(A(q)) for q in nodes]
    d=data[0][1]
    assert d>1 and data[0][2]<A('.2')
    assert data[-1][1]<A('.019')
    U=I(.8,1)/(d*d)-2/d
    assert U>A('-1.7') and U<0
    for (n,d,a,b),(N,_,g,h) in zip(data,data[1:]):
        t=(N/n).log()
        assert t>0 and b>h
        la=a.log()
        lg=g.log()
        for j in range(200):
            v=I(j,j+1)/200
            x=v*t
            dd=d*(-x/2).exp()
            low=(la+(lg-la)*v).exp()
            high=(la+b*x).exp().min((lg+h*(x-t)).exp())
            aa=low.union(high)
            delta=(1-aa-dd)/(dd*dd)
            assert abs(delta)<A('.32') and (1-aa)/dd<A('1.05')
            step=(t/200)*delta
            span=U.union(U+step)
            assert span>A('-1.7') and span<0
            U+=step
    print('Sound law checked at',len(nodes),'anchors. U at Q=16',U,flush=True)


# Each scalar carries the common-profile value x, actual value y, and
# a row c with y-x = c dot (actual inputs - common-profile inputs).
class Pair:
    def __init__(self,x,y=None,c=0):
        self.x=x
        self.y=x if y is None else y
        self.c=c

    def new(self,v):
        return v if isinstance(v,Pair) else Pair(v)

    def __add__(self,v):
        v=self.new(v)
        return Pair(self.x+v.x,self.y+v.y,self.c+v.c)
    __radd__=__add__

    def __neg__(self):
        return Pair(-self.x,-self.y,-self.c)

    def __sub__(self,v):
        return self+(-v)

    def __rsub__(self,v):
        return (-self)+v

    def __mul__(self,v):
        v=self.new(v)
        return Pair(self.x*v.x,self.y*v.y,self.x*v.c+self.c*v.y)
    __rmul__=__mul__

    def __truediv__(self,v):
        v=self.new(v)
        assert abs(v.x)>0 and abs(v.y)>0
        x=self.x/v.x
        return Pair(x,self.y/v.y,(self.c-x*v.c)/v.y)

    def __rtruediv__(self,v):
        return self.new(v)/self


def test(t,a,vec):
    nu,p,z,e,Y,q,R,L,U=vec
    v=(p-Y)/z
    T=(v*p-e)/z
    D=v*v-a
    F=t*R/z
    J=-q/R
    l=L/R
    k=U/R
    eta=(v+(v*J-a)*F)/(1+(J-v)*F)
    b=J+(J*J-a)*F
    DJ=J+(eta-J)*l+(eta*J-a)*k
    dbb=(1+2*J*F)*DJ+J+F*((J*J-a)*(1+l-eta*k+(J+eta)*F)-a-nu)
    V=D-1.5*v*p/z+T
    B1=(D-(2*v*v+a+nu)*T/D)/(v+b)
    B2=1.5*v*T/((v+b)*(v+b))
    return (-V+nu*T/D+B1*(b-v/2)+B2*dbb).c


def baseline(t,B):
    w=(1-4*t*B).sqrt()
    p=1+(w-1)/B
    z=1+(1/w-1)/B
    Y=-2*t/w
    e=p/2+t*(1-B)
    q=2/w**3
    R=-2*q
    L=-4*(1+2*t*B)/w**5
    U=-2*L-R
    return [A(0),p,z,e,Y,q,R,L,U]


N=64
basis=np.eye(9,dtype=object)
Cata=[A(2*comb(2*m,m))/(m+1) for m in range(N+1)]
da=I(-1.003,-.997)
de=I(1.965,2.002)
db=I(.48,.52)
tail=eps(10)


def mkbase():
    # Normalized Volterra defects, without the arctangent correction.
    C=[A(0),A(8)/3+I(-.004,.004)]
    E=[A(0),I(-3.4,0)]
    Cp=[A(0),A(2)+I(-.002,.002)]
    Ep=[A(0),I(-1.7,0)]
    for m in range(2,N+1):
        c=C[-1]+I(.99999,1.00001)
        e=E[-1]+I(-.32,.32)-I(0,1.1025)*C[-1]
        Cp.append(c*m/(m-.5))
        Ep.append(e*m/(m-1))
        C.append(Cp[-1]*(m+1)/(m+.5))
        E.append(Ep[-1]*(m+1)/m)
    return C,E,Cp,Ep


C,E,Cp,Ep=mkbase()


@lru_cache(None)
def coefficients(j,k):
    d=I(j,j+1)/k
    B=1+d*da
    f=4*pi*pi
    out=[]
    dx=A(0)
    for m in range(1,N+1):
        dx=dx*B-da
        h=C[m]+d*E[m]-dx
        g=Cp[m]+d*Ep[m]-dx
        b=A(1)
        for i in range(1,m+1):
            l=m-i
            b=b*f*(l+1)*(l+2)/((2*i)*(2*i+1))
            w=(-1)**(i+1)*b*d**(2*i-1)
            h+=w*(1-d*(C[l]+d*E[l]))
            g+=w*(l+1)/(m+1)*(1-d*(Cp[l]+d*Ep[l]))
        out.append((m,Cata[m]*h,Cata[m]*(m+1)*g))
    return d,B,out[::-1]


def verify(t,d,B,coeff):
    # First enclose the inputs, then dot the row into each coefficient
    # before summing. The two occurrences of the same error use the
    # same coefficient interval throughout.
    scale=t*d
    p=z=e=Y=q=R=L=U=A(0)
    for m,h,g in coeff:
        i=2*m+1
        p=t*p+h
        z=t*z-i*h
        e=t*e-(h-g)/(2*m)
        Y=t*Y+g
        q=t*q-i*g
        R=t*R+i*(i+1)*h
        U=t*U-i*(i+1)*(i+2)*h
        L=t*L+i*(i+1)*g
    changes=[db,t*p,t*z,de+da+t*e,t*Y,q,R,L,U]
    vec=[Pair(x,x+scale*(y+tail),row)
         for x,y,row in zip(baseline(t,B),changes,basis)]
    nu,p,z,e,Y,q,R,L,U=test(t,t*B,vec)
    ans=A(0)
    for m,h,g in coeff:
        i=2*m+1
        fh=t*(p-i*z-e/(2*m))+i*(i+1)*(R-(i+2)*U)
        fg=t*(Y+e/(2*m))-i*q+i*(i+1)*L
        ans=t*ans+fh*h+fg*g
    ans+=db*nu+e*(de+da)+tail*sum(abs(x) for x in [p,z,e,Y,q,R,L,U])
    assert ans.is_finite()
    return ans


def main():
    assert __debug__
    calibrate()
    ctx.prec=128
    count=0
    minbound=A(100)
    stack=[(i,1000,j,1000) for j in range(19) for i in range(90)]
    while stack:
        i,n,j,k=stack.pop()
        ans=verify(I(i,i+1)/n,*coefficients(j,k))
        if ans>A('.05'):
            minbound=minbound.min(ans.lower())
            count+=1
        else:
            assert n<128000,(i,n,j,k,ans)
            if n<8000:
                stack.extend((ii,2*n,j,k) for ii in (2*i,2*i+1))
            else:
                stack.extend((ii,2*n,jj,2*k) for ii in (2*i,2*i+1) for jj in (2*j,2*j+1))
    print('Certified boxes',count,'lower bound',minbound,flush=True)


if __name__=='__main__':
    main()
