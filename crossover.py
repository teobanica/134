"""Weak coupling, fixed drop. Requires mpmath, NumPy and SciPy."""
from turning import Model, pi, sqrt, np
from mpmath import mp

def profile(w,dps=24):
    """Return nu, D, F, M, logarithmic derivative, H at parameter w."""
    with mp.workdps(dps):
        w=mp.mpf(w)
        sign=mp.sign(w)
        if not w: return (0.,0.,0.,0.,.5,1.)
        def transform(s):
            z=s/(2*mp.pi)
            B=mp.loggamma(z)-(z-mp.mpf('.5'))*mp.log(z)+z-mp.log(2*mp.pi)/2
            return mp.exp(-sign*B)
        H,T,I,I3=[sign**(k-1)*mp.invertlaplace(lambda s:transform(s)/s**k,abs(w),
                             method='cohen') for k in range(1,5)]
        nu=T/H
        D=3*nu**2/8
        F=3*(nu*T-I)/4
        M=(nu*T-2*I)/(16*mp.pi)-nu**2*T/8+15*(nu*I-I3)/32
        return tuple(map(float,[nu,D,F,M,F/(2*D*H),H]))

if __name__=="__main__":
    for w in [1,-1]:
        a=profile(w)
        np.testing.assert_allclose(a,profile(w,36),rtol=2.e-12)
        nu,D,F,M,e,H=a
        print("w, nu, D, F, M, e, H",w,*a)
        for q in [20,40,80]:
            m=Model(q*22)
            B,z,y,Q,s=m.state(q,-w,D)
            val=B/m.gas(q).d
            print("q, w at finite q, B/d_h, scaled difference, e",q,s-Q,val,q*(val-F),B/(2*D*z))
    # Figure 3. Abscissa log10 D, ordinate d log sqrt(D) / d log B.
    for sign in [1,-1]:
        print("curve",sign)
        curve=[profile(sign*10**x) for x in np.linspace(-2.6,3,57)]
        print(" ".join("(%0.6f,%0.7f)"%(np.log10(row[1]),row[4]) for row in curve))
        assert np.all(sign*np.diff([row[4] for row in curve])>0)
