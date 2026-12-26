import joint as J
from joint import A,ctx,iv,error,ker,indices,la,arb_poly
from hdata import hdata
class S:
    """Centered slopes with independent increments in [-1,1]."""
    __slots__=('a','u','v')
    def __init__(s,a,u=0,v=0):s.a=a;s.u=u;s.v=v
    def val(s):return s.a+error(s.u)+error(s.v)
    def __neg__(s):return S(-s.a,-s.u,-s.v)
    def __add__(s,x):
        if isinstance(x,S):return S(s.a+x.a,s.u+x.u,s.v+x.v)
        return S(s.a+x,s.u,s.v)
    __radd__=__add__
    def __sub__(s,x):return s+(-x)
    def __rsub__(s,x):return -s+x
    def __mul__(s,x):
        if isinstance(x,S):
            r=x.val()
            return S(s.a*x.a,s.u*r+s.a*x.u,s.v*r+s.a*x.v)
        return S(s.a*x,s.u*x,s.v*x)
    __rmul__=__mul__
    def __truediv__(s,x):
        if isinstance(x,S):
            r=x.val()
            b=s.a/x.a
            return S(b,(s.u-b*x.u)/r,(s.v-b*x.v)/r)
        return S(s.a/x,s.u/x,s.v/x)
    def __rtruediv__(s,x):return S(x)/s
def Hdata(mid,rad,get):
    val=get(mid)
    sc=(1+mid*mid).sqrt()
    r=rad/sc
    assert 0<r<A('.1')
    dx=sc/10**6
    v=get(mid+dx)
    a=val[2]
    first=[rad*((v[0]-val[0])/dx+error(100*a*dx/sc**4)),rad*val[0],rad*val[1]]
    first+=[rad*k*(val[k+1]-val[k+2])/mid for k in range(1,len(val)-2)]
    for i in range(len(first)):
        first[i]+=error(r**2*([100*a/sc**2,25*a/sc][i] if i<2 else 5*val[i]))
    return [S(x,d) for x,d in zip(val,first)]
def polys(H):
    out=[]
    for row,k in zip(ker,indices):
        a=[]
        for col in zip(*row):
            p=arb_poly([x*z.a for x,z in zip(col,H[2+k:])])
            u=arb_poly([x*z.u for x,z in zip(col,H[2+k:])])
            a.append((p,u,p.derivative()))
        out.append(a)
    return out
def local(h,H,pol,x,xr,low):
    w=S(x,0,xr)
    if low:
        z=w;y=z*h
    else:
        y=w;z=y/h
    b=z.val()
    zz=b*b
    p=(1-z*(la+z*iv('.198','.208')+error(A('3e-9'))))/4
    Y=y.val()
    e=J.ends([q.val() for q in H[:6]],Y)
    def piece(i):
        s=[]
        for P,U,D in pol[i]:
            a=D(Y)
            s.append(S(P(y.a),U(Y)+a*y.u,a*y.v))
        return s[0]+z*(s[1]+z*s[2])+error(zz*e[i])+error(A('1e-14'))
    u,v,f,T,I,C,F,K,L=map(piece,range(9))
    c=J.c[0]
    c0=c[0]+z*(c[1]+z*c[2])+error(zz*J.e0)
    J.step=h
    d=J.output(p,y,z,H[0]+z*c0*H[1]+z*z*u,H[1]+z*v,H[2]+y*f,H[3]+y*T,H[4]/2+y*I,C,F,K,L)
    return d.val()
def testrow(lo,hi,get=hdata,depth=0):
    m=(lo+hi)/2
    r=(hi-lo)/2
    h=S(m,r)
    H=Hdata(m,r,get)
    pol=polys(H)
    low=hi<=8
    cap=A(1)/33 if low else min(hi/33,A(1)/2)
    def visit(a,b,n=0):
        val=local(h,H,pol,(a+b)/2,(b-a)/2,low)
        if val>0:return 1,val.lower()
        if n>=8+depth:return None
        mid=(a+b)/2
        R=visit(mid,b,n+1)
        if R is None:return
        L=visit(a,mid,n+1)
        if L is not None:return L[0]+R[0],min(L[1],R[1])
    val=visit(A(0),cap)
    if val is not None:return (1,*val)
    if depth>9:
        raise ArithmeticError("subdivision")
    L=testrow(lo,m,get,depth+1)
    R=testrow(m,hi,get,depth+1)
    return L[0]+R[0],L[1]+R[1],min(L[2],R[2])
def row(t):
    k,i,n=t
    u=A(2)**k if k>=0 else A(0)
    w=A(max(1,2**k))/n
    a,b,c=testrow(u+i*w,u+(i+1)*w)
    assert c>A("5e-9")
    return a,b,float(c)
if __name__=="__main__":
    from multiprocessing import Pool
    import sys
    hdata(A(1))
    with Pool(int(sys.argv[1]) if len(sys.argv)>1 else 1) as pool:
        for k,n in enumerate([16,16,24,32,64,160,256,320],-1):
            values=pool.map(row,[(k,i,n) for i in range(n)],chunksize=2)
            a,b,c=zip(*values)
            print(k,sum(a),sum(b),min(c),flush=True)
