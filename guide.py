"""Synthetic two-hole ambiguity for the smooth guide in Section 12."""
from turning import Model, np, sqrt, pi, brentq
from experiment import F, v0, ci, ui
from scipy.optimize import root

def run(order):
    M=Model(order)
    Q=brentq(lambda q:M.gas(q).c-ci*.001/v0,40.,60.)
    j0=M.gas(Q).n*ui*.001/v0
    q0=brentq(lambda q:M.horizon(q)[0]-j0,80.,89.)
    a=M.state(q0,1,59.)[0]/59.
    b=M.state(q0,1,118.)[0]/118.
    print("order, two drops, two ratios, two energies (Hz)",order,F*59,F*118,a,b,F*59*a,F*118*b,flush=True)
    def pair(q,Y):
        j,C=M.horizon(q)
        g=M.gas(Y)
        u=j/g.n
        D=g.mu+.5*u*u-C
        return D,g.B(u)[0]/D if q!=Y else M.gas(q).d
    def level(q):
        y1=brentq(lambda y:pair(q,y)[1]-a,q,q+20,xtol=2.e-10)
        D=pair(q,y1)[0]
        y2=brentq(lambda y:pair(q,y)[0]-2*D,y1,y1+12,xtol=2.e-10)
        return pair(q,y2)[1]
    cuts=[level(q) for q in (50.,65.,100.,115.)]
    assert cuts[0]>b>cuts[1] and cuts[2]>b>cuts[3]
    print("second ratios at four cuts",cuts,flush=True)
    def constraints(v):
        q,p,r=v
        x,A=pair(q,p)
        y,B=pair(q,r)
        return np.array([A-a,B-b,(y-2*x)/x])
    results=[]
    for init in [[55.,66.68,72.47],[q0,91.396,94.390],[112.,116.86,118.94]]:
        q,p,r=root(constraints,init,tol=2.e-9).x
        assert np.max(abs(constraints([q,p,r])))<1.e-7 and q<p<r
        x=pair(q,p)[0]
        scale=59*F/x
        J=2*pi*scale*M.horizon(q)[0]
        b3=M.state(q,1,.01/scale)[0]*scale
        row=[q,x,sqrt(scale/F),J,b3]
        print("q, x1, g/g0, J, third frequency (Hz)",*row,flush=True)
        results.append(row)
    assert np.all(np.diff(results,axis=0)[:,0]>5.)
    return np.array(results)
if __name__=="__main__":
    np.testing.assert_allclose(run(1800),run(2160),rtol=3.e-6)

