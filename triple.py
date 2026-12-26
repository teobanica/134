"""Illustration of the three solutions in Section 9."""
from turning import Model, brentq

def hole_triple(N=1536):
    """Two hole measurements at drops x and 3x, on F(x,j)=36."""
    M=Model(N)
    def row(qh):
        j,ch=M.horizon(qh)
        def pair(q):
            g=M.gas(q)
            u=j/g.n
            D=g.mu+0.5*u*u-ch
            return D,g.B(u)[0]/D if q!=qh else g.d
        q1=brentq(lambda q:pair(q)[1]-36.,qh,qh+12,xtol=1.e-10)
        x=pair(q1)[0]
        q2=brentq(lambda q:pair(q)[0]-3*x,q1,q1+8,xtol=1.e-10)
        return qh,j,x,q1,q2,pair(q2)[1]
    grid=[47.,54.,69.,83.]
    print('Hole cuts, N =',N,[float(row(q)[-1]) for q in grid])
    for lo,hi in zip(grid,grid[1:]):
        qh=brentq(lambda q:row(q)[-1]-46.39,lo,hi,xtol=1.e-7)
        print('Qh, j, x, Q1, Q2, F2',*row(qh))

if __name__=="__main__":
    for N in [1280,1536]: hole_triple(N)
