from flint import arb as A,ctx
from math import comb, factorial
ctx.prec=150
la=1/A.pi()
def kernels(n):
    F=[[A(0) for i in range(3)] for j in range(n+1)]
    G=[[A(0) for i in range(3)] for j in range(n+1)]
    F[0][0]=A(1)/2
    for j in range(n+1):
        for i in range(3):
            c=la*(i+j) if i else A(0)
            G[j][i]=(F[j][i]/2-c*G[j][i-1])/(1+i+j)
            if j<n:F[j+1][i]=(-(i+j+1)*F[j][i]-c*F[j][i-1]+G[j][i]/2)/(j+1)
    return F,G
def bd(C,k,b):
    # Bound d^k/dy^k for y in [0,b]
    n=len(C)-1-k
    D=[c*b**i*comb(i+k,k)*factorial(k)/comb(n,i) for i,c in enumerate(C[k:])]
    return max(abs(sum(D[i]*comb(j,i) for i in range(j+1))).upper() for j in range(n+1))
def rows(n=112,b=A('.5')):
    F,G=kernels(n)
    v=A(1)/33
    for Y,M in zip((F,G), (('.0055','.009','.031'),('.003','.0022','.0042'))):
        con=[[a*(i+j+1) for j,a in enumerate(l)] for i,l in enumerate(Y)]
        for k in range(3):
            m=[bd(col,k,b)+A('1e-14') for col in zip(*con)]
            m0=sum(x*v**i for i,x in enumerate(m))
            assert A('.010')*m0+v*la*m[2]<A(M[k])
            print(k,*map(float,m),float(m0),float(A('.010')*m0+v*la*m[2]))
if __name__=="__main__":rows()
