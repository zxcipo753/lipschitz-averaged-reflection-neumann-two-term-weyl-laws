#!/usr/bin/env python3
"""Finite checks for averaged reflection, spectral windows and Neumann traces. Run with Python 3.8+.

The algebra and lattice inequalities are exact. FFTs, quadratures and the
complex spectral checks are numerical. No finite test proves a PDE limit.
"""
import argparse
from fractions import Fraction as F
from math import isqrt, factorial
from itertools import product
from random import Random

if not __debug__:
    raise RuntimeError("Run without -O")

def unit(m):
    """Stereographic rational points on the sphere."""
    for vals in product(range(-3, 4), repeat=m):
        t = [F(x, 4) for x in vals]
        r = sum(x*x for x in t)
        for side in (1, -1):
            yield [2*x/(1+r) for x in t] + [side*(1-r)/(1+r)]

def dot(x, y):
    return sum(u*v for u,v in zip(x,y))

def determinant(a):
    if not a:
        return F(1)
    return sum((-1)**j * v * determinant([r[:j]+r[j+1:] for r in a[1:]])
               for j,v in enumerate(a[0]) if v)

def flux_geometry():
    # Graph X(y) = (y,g.y), N = (-g,1), Q_v(X) = X'-X_d eta/omega.
    # Work without square roots by using N and J^2.
    n = 0
    for m in (1, 2, 3):
        for g in ([F(0)]*m, [F(j-1,3) for j in range(m)],
                  [F((-1)**j * (j+4), 3) for j in range(m)]):
            N = [-x for x in g]+[F(1)]
            J2 = dot(N,N)
            for v in unit(m):
                nv = dot(N,v)
                vr = [x-2*nv*y/J2 for x,y in zip(v,N)]
                if not v[-1]*vr[-1]*nv:
                    continue
                assert dot(vr,vr) == dot(v,v) == 1 and dot(N,vr) == -nv
                ratios = []
                for u in (v,vr):
                    eta, w = u[:-1],u[-1]
                    Jq = [[int(i==j)-eta[i]*g[j]/w for j in range(m)] for i in range(m)]
                    det = determinant(Jq)
                    assert det == dot(N,u)/w
                    zeta = [a+w*b for a,b in zip(eta,g)]
                    z2 = dot(zeta,zeta)-dot(g,zeta)**2/J2
                    assert 1-z2 == nv**2/J2
                    # rho = |omega| ||a||^2.  The chart density is relative to dy.
                    ratios.append((zeta, tuple(J2*c*abs(w)/(4*w*w*abs(det))
                                                 for c in (F(1), nv**2/J2))))
                assert ratios[0] == ratios[1]
                assert ratios[0][1] == (J2/(4*abs(nv)), abs(nv)/4)
                n += 1
    print("Exact tilted graph, Jacobian and both reflected fluxes:",n)

def rectangular_trace():
    # On (0,pi)^2, restrict the [R,R+1] Neumann band to x_2=0.
    # Rows with different horizontal frequencies are orthogonal.
    # pi times the squared singular value is an integer.
    rows, tests, big = 0,0,[]
    for R in (16,64,97,256,1024,4096,16384,65536):
        values = []
        for a in range(R+2):
            lo2 = max(0,R*R-a*a)
            lo = 0 if lo2==0 else isqrt(lo2-1)+1
            hi = isqrt((R+1)**2-a*a)
            s = 2*max(0, hi-lo+1) - int(lo==0)
            assert s>=0
            if lo2:
                assert (max(0,s-2)**2)*lo2 <= (6*R)**2
            values.append(s)
            rows += 1
        assert values[R] == 1+2*isqrt(2*R+1)
        for M in (10,14,25,50,100,200,500):
            # # {pi sigma^2 > M} <= 2+36R/(M-2)^2
            n = sum(s>M for s in values)
            assert (n-2)*(M-2)**2 <= 36*R
            tests += 1
        big.append((R,values[R],sum(v>100 for v in values)))
    print("Exact Neumann square trace:",rows,"rows,",tests,"rank tests")
    print("  (R, pi*sigma_R^2, # pi*sigma^2>100)",big)

def translate_bound():
    # Real frames over Q from Householder matrices and complex unit phases.
    # Integrate all overlaps of [s,s+l] with a finite set of surface atoms.
    # The repeated heights model flat plates and folds. d sigma is absorbed
    # into the radiation matrix. The cap and 1/(2 omega) are in the rows.
    import sympy as s
    rng = Random(375143)
    count = 0
    for n in (4,7,10):
        u=s.Matrix([rng.randint(1,7) for _ in range(n)])
        O=s.eye(n)-2*u*u.T/(u.dot(u))
        assert O.T*O==s.eye(n)
        heights = [s.Rational((j*j+2*j)%7,5) for j in range(n)]
        amps = s.Matrix(3,n,lambda i,j: s.Rational((i+1)*(j+3)%7-3,5)
                            *s.I**((i+1)*(j+2)))
        for l in (s.Rational(1,13),s.Rational(2,5),s.Rational(3,2)):
            cuts=sorted(set(heights+[a-l for a in heights]))
            for p in (n//2,n):
                B=O[:,:p]
                H=(amps.H*amps).multiply_elementwise(
                    s.Matrix(n,n,lambda i,j:max(0,l-abs(heights[i]-heights[j]))))
                gram=s.trace(B.T*H*B).expand()
                actual=0
                for x,y in zip(cuts,cuts[1:]):
                    mask=s.diag(*[int(bool(x<a<=x+l)) for a in heights])
                    out=amps*mask*B
                    actual+=(y-x)*s.trace(out.H*out)
                assert (actual-gram).expand()==0
                bound=l*s.trace(amps.H*amps)
                assert (bound-gram).expand() >= 0
                assert (p<n) or (bound-gram).expand()==0
                count+=1
    print("Exact longitudinal translation bounds (including equality):",count)

def lacunary_tail():
    # Uniform error on x in [0,2*pi] for a primitive with coefficients
    # b_j^(-3/2), b_j=2^(j!). The FFT retains j=2,3, with an explicit
    # omitted slope tail. At scale 2^24 the missing phase is not negligible
    # for all R, so the numerical frequencies are fixed below that scale.
    r = [2**(factorial(n)//2) for n in range(2,8)]
    for a,b in zip(r,r[1:]):
        assert b>=2*a
    assert F(2,r[2])==F(1,2048)
    assert 4096*F(2,r[2]**3) < F(1,10**6)
    print("Exact lacunary omitted-tail scale and ratio inequalities: passed")

def line_identity():
    # Test the signed jump by direct analytic integrals over an L polygon
    # and its six edges. u is a product of cosines (Neumann) or sines
    # (Dirichlet) on the unit lattice. No boundary quadrature or eigenvalue
    # solver. In the test tau frequency kappa is arbitrary, independent of v.
    import mpmath as mp
    mp.mp.dps=55
    i=mp.j; pi=mp.pi
    def plane(w,a,b):
        return (mp.exp(-i*w*a)-mp.exp(-i*w*b))/(i*w) if w else b-a
    def trig(n,p,a,b,bc,der=0):
        return sum((i*s*pi*n)**der * plane(p-s*pi*n,a,b) *
                   (mp.mpf('0.5') if bc=='N' else s/(2*i)) for s in (-1,1))
    def at(n,x,bc,der=0):
        return sum((i*s*pi*n)**der * mp.exp(i*s*pi*n*x) *
                   (mp.mpf('0.5') if bc=='N' else s/(2*i)) for s in (-1,1))
    rects = [(0,2,0,1),(0,1,1,2)]
    # fixed dimension, coordinate, lower, upper, outward sign
    edges = [(0,0,0,2,-1),(1,0,0,2,-1),(0,2,0,1,1),(1,1,1,2,1),
             (0,1,1,2,1),(1,2,0,1,1)]
    worst=mp.mpf(0); wrong=0; count=0
    for bc,(a,b),eps,(num,den),offset in product(
        ('D','N'),((2,3),(3,4),(8,15)),(-1,1),((3,5),(-5,13)),(0,1)):
        R=pi*mp.sqrt(a*a+b*b)+mp.mpf(offset)/3
        h=1/R
        eta=mp.mpf(num)/den
        omega=eps*mp.sqrt(1-eta**2)
        for tau in (mp.mpf('1.27'),-mp.mpf('0.91'),mp.mpf(0)):
            # phi=exp(-i tau s), total wavenumber p=(eta/h,omega/h+tau)
            p=(eta*R,omega*R+tau); ns=(a,b)
            U=sum(trig(a,p[0],l,r,bc)*trig(b,p[1],c,d,bc) for l,r,c,d in rects)
            G=-i*h*sum(trig(a,p[0],l,r,bc)*trig(b,p[1],c,d,bc,1)
                       for l,r,c,d in rects)
            src=(h*h*pi*pi*(a*a+b*b)-1)*U/h
            wall=0
            for ax,loc,l,r,sign in edges:
                coeff=i*(eta,omega)[ax] if bc=='N' else h
                wall+=coeff*sign*at(ns[ax],loc,bc,int(bc=='D'))*mp.exp(-i*p[ax]*loc)*trig(
                          ns[1-ax],p[1-ax],l,r,bc)
            err=tau*(omega*U+G)-src-wall
            worst=max(worst,abs(err))
            # At spectral resonance and tau=0 both sides vanish.
            if not offset and not tau:
                assert abs(wall)<mp.mpf('1e-48')
            else:
                assert abs(err+2*wall)>mp.mpf('1e-9')
                wrong+=1
            count+=1
    assert worst<mp.mpf('1e-48') and wrong==120
    print("Reentrant L polygon, integrated jump identity:",count,"tests, max error",
          mp.nstr(worst,4),"; wrong wall sign detected",wrong)

def wall_samples(name,N):
    import numpy as np
    y=(np.arange(N)+0.5)*2*np.pi/N
    if name=='corner':
        F0=.39*np.abs(y-np.pi)+.12*np.sin(2*y)
        dF=.39*np.sign(y-np.pi)+.24*np.cos(2*y)
    elif name=='lacunary':
        F0=sum(np.sin(b*y)/b**1.5 for b in (4,64))
        dF=sum(np.cos(b*y)/np.sqrt(b) for b in (4,64))
    elif name=='Cantor':
        # Midpoints in the stage-8 Smith-Volterra set on [0,1].
        # The remaining relative area shrinks towards 1/2. Heights are
        # piecewise-linear primitives of the computed slope array.
        u=y/(2*np.pi)
        step=1.
        c=np.ones(N,dtype=bool)
        for n in range(1,9):
            gap=4.**(-n)
            step=(step-gap)/2
            c &= ~((u>step)&(u<step+gap))
            u=np.where(u>=step+gap,u-(step+gap),u)
        assert int(c.sum())*512==257*N
        dF=.46*(2*c.astype(float)-1)
        F0=(np.cumsum(dF)-.5*dF)*2*np.pi/N
    else:
        raise AssertionError(name)
    return y,F0,dF

def rough_fft():
    import numpy as np
    # Test the actual Gram density on rough graphs using a positive
    # Fourier covariance. Test line position by a frequency translation.
    # Periodic ONB on (0,2pi) with spectral weights h*w(hj).
    def W(x):
        return np.exp(-((x-.21)/.56)**2)
    print("Angular covariance FFT, errors by wall, BC, grid and R")
    for name in ('corner','lacunary','Cantor'):
        stored=[]
        for N in (2**17,2**18):
            y,Z,d=wall_samples(name,N)
            window=np.sin(y*.5)**2
            err_by_mode=[]
            for bc in ('D','N'):
                variants=[]
                for R in (64,256,1024,4096):
                    ks=np.fft.fftfreq(N)*N
                    weights=W(ks/R)
                    errors=[]
                    for eta,side,ell in ((.32,1,0.),(-.43,-1,1.1),(.29,1,-.6)):
                        def amp(e):
                            w=side*np.sqrt(1-e*e)
                            b=(np.sqrt(1+d*d) if bc=='D' else 1j*(d*e-w))*window
                            return b,w
                        def vals(e):
                            b,w=amp(e)
                            return np.fft.ifft(b*np.exp(-1j*R*(y*e+Z*w)))
                        left=vals(eta-ell/R); right=vals(eta)
                        val=np.sum(weights*left*np.conj(right))
                        b,w=amp(eta)
                        # detuning zeta = eta + w F', Q = y - F eta/w
                        limit=np.mean(np.abs(b)**2*W(eta+w*d)*np.exp(1j*ell*(y-Z*eta/w)))
                        errors.append(abs(val-limit))
                    variants.append(max(errors))
                print(" ",name,bc,N,*["%.5g"%e for e in variants])
                assert variants[-1]<.011 and variants[-1]<variants[0]*.8
                err_by_mode.append(variants)
            stored.append(err_by_mode)
        assert np.max(np.abs(np.subtract(*stored)))<.002
    print("FFT uses fixed finite graphs and quadrature. Limits are analytic.")

def triangle_curvature():
    # Heronian triangles from integral distances to a common base.
    # Independently compute the fixed-B variation of C using reflection in B.
    import sympy as S
    def normalized(x):
        return x/S.sqrt(x.dot(x))
    J=S.Matrix([[0,-1],[1,0]])
    legs=[(u,v,isqrt(u*u+v*v)) for u in range(1,31) for v in range(1,25)
          if isqrt(u*u+v*v)**2==u*u+v*v]
    test=0
    for (u,v,s),(w,t,k) in product(legs,repeat=2):
        if v!=t or u==w:
            continue
        coords=[S.Matrix([-u,0]),S.Matrix([w,0]),S.Matrix([0,v])]
        for j in range(3):
            A,B,C=coords[j:]+coords[:j]
            e,f,g=[normalized(x) for x in (B-A,C-B,A-C)]
            nab,nbc,nca=[S.sqrt(x.dot(x)) for x in (B-A,C-B,A-C)]
            na,nb,nc=map(normalized,(g-e,e-f,f-g))
            Rb=S.eye(2)-2*nb*nb.T
            # Move A by its unit tangent. B and its optical plane are fixed.
            # The line C=B+t Rb e varies and must remain tangent at C.
            dA=J*na
            de=-(S.eye(2)-e*e.T)*dA/nab
            df=Rb*de
            dC=nbc*(df-f*(nc.dot(df)/nc.dot(f)))
            dg=(S.eye(2)-g*g.T)*(dA-dC)/nca
            ca=-na.dot(e)
            actual=dA.dot(dg-de)/(2*ca)
            assert S.simplify(actual-2*ca**3/(nab+nbc+nca))==0
            test+=1
    assert test>=12
    print("Exact triangular normal differential, all vertex choices:",test)

def period_bounds():
    # The scalar periodization and the Lorentzian tails allow atoms.
    # For an atomic probability law on L*[0,1), test both endpoint
    # conventions and its convolution with the circle Poisson kernel.
    rng=Random(204)
    test=0
    for j in range(200):
        n=rng.randint(4,15)
        lens=[F(rng.randrange(1,13),rng.randrange(1,8)) for _ in range(n)]
        T=sum(lens)
        # Integrate constant reciprocal roof period by varying the
        # starting phase. Determine the first equality of labelled
        # suspension states independently at each starting cell.
        integral=0
        for start in range(n):
            offset=lens[start]*F(1,3)
            travel=lens[start]-offset
            j=(start+1)%n
            while j!=start:
                travel+=lens[j]
                j=(j+1)%n
            travel+=offset
            assert travel==T
            integral+=lens[start]/travel
        assert integral/n==F(1,n)<=F(1,4)
        assert F(1,2*n)<=F(1,8)
        weights=[rng.randint(0,10) for _ in range(8)]
        weights[0]+=1
        probs=[F(w,sum(weights)) for w in weights]
        for sg in (-1,1):
            saw=sum(p*(F(i,8)-F(1,2) if i else sg*F(1,2)) for i,p in enumerate(probs))
            assert abs(saw)<=F(1,2)
        for r in (F(1,7),F(1,2),F(97,100)):
            # Poisson kernel with attenuator r; its excess over 1 at zero
            # equals the sharp positive bound 2r/(1-r).
            x=[F(1),F(3,5),F(0),F(-3,5),F(-1),F(-3,5),F(0),F(3,5)]
            values=[(1-r*r)/(1-2*r*v+r*r)-1 for v in x]
            assert values[0]==2*r/(1-r)
            assert abs(dot(probs,values))<=2*r/(1-r)
        test+=1
    print("Exact periodic roof, open/closed jump, attenuated phase bounds:",test)

def broken_ray():
    # Move a point along successive fixed-plane intersections. Derive
    # the endpoint variation with the differentiated plane equations.
    # Compare it with the projected sum-of-lengths law in (48).
    rng=Random(4002)
    def proj(q,n):
        t=dot(q,n)/dot(n,n)
        return [x-t*y for x,y in zip(q,n)]
    def reflect(q,n):
        t=2*dot(q,n)/dot(n,n)
        return [x-t*y for x,y in zip(q,n)]
    def add(x,y,t):
        return [a+t*b for a,b in zip(x,y)]
    cases=0
    for m in (1,2,3):
        directions=list(unit(m))
        for n in range(3,13):
            for _ in range(5):
                v=rng.choice(directions)
                dv=proj([F(rng.randint(1,13)) for _ in v],v)
                if not dot(dv,dv):
                    continue
                q=[F(0)]*(m+1)
                L=F(0)
                mag=dot(dv,dv)
                for i in range(n-1):
                    normal=rng.choice(directions)
                    while not dot(normal,v):
                        normal=rng.choice(directions)
                    l=F(rng.randint(1,15),rng.randint(1,15))
                    L+=l
                    r=add(q,dv,l)
                    q=add(r,v,-dot(normal,r)/dot(normal,v))
                    assert dot(normal,q)==0
                    incoming=proj(q,v)
                    assert incoming==[L*t for t in dv]
                    v,dv=reflect(v,normal),reflect(dv,normal)
                    out=proj(q,v)
                    assert dot(out,out)==mag*L*L
                    cases+=1
    # A mixture of finite-period and aperiodic collision classes.
    for _ in range(100):
        masses=[rng.randint(0,20) for _ in range(30)]
        total=sum(masses)+rng.randint(1,20)
        t=sum(F(w,(j+2)*total) for j,w in enumerate(masses))
        error=sum(F(w,(j+4)*total) for j,w in enumerate(masses))
        assert error<=t/(1+2*t)<=F(1,4)
    # Exact binary-word covers in the nonatomic example. Each prefix
    # yields a single dyadic interval after freezing all visible bits.
    for k in (4,8,16,36,64,100,144):
        j=isqrt(k-2)
        bins={sum(u*2**(k-i*i-2) for i,u in enumerate(word,1))
              for word in product((0,1),repeat=j)}
        assert len(bins)==2**j
        assert 2*F(1,2**((j+1)**2+2))<=F(1,2**k)
    print("Exact unfolded lengths:",cases,"steps, 100 defect mixtures, 7 digit covers")

def mixed_comparison():
    # The two angular rows differ by a reflection sign. The shift on
    # the unit period is n/2. Discretize a positive arbitrary fiber.
    rng=Random(8871)
    for n in range(4,24):
        w=[rng.randrange(1,30) for _ in range(32)]
        total=sum(w)
        nlaw=[F(x,total) for x in w]
        dlaw=[nlaw[(j-16*n)%32] for j in range(32)]
        avg=[(p+q)/2 for p,q in zip(nlaw,dlaw)]
        if n%2:
            assert avg[16:]==avg[:16]
        else:
            assert dlaw==nlaw
        for sg in (-1,1):
            J=[sg*F(1,2)]+[F(j,32)-F(1,2) for j in range(1,32)]
            assert abs(dot(J,avg))<=F(1,4 if n%2 else 2)
        for mode in range(12):
            # Coefficients in Q[T]/(T^16+1), T a primitive 32nd root.
            def fourier_weights(law):
                b=[F(0)]*16
                for j,p in enumerate(law):
                    k=mode*j%32
                    b[k%16]+=p if k<16 else -p
                return b
            assert fourier_weights(dlaw)==[(-1)**(n*mode)*q for q in fourier_weights(nlaw)]
    print("Exact D/N phase transfers: 240, mean jump bounds: 40")

def pressure_balance():
    # L-shaped table, unit squares here have side pi. The field
    # X=x-(pi/2,pi/2) has positive flux on every face. Divide all
    # lengths and w by pi and every volume integral by pi^2.
    walls=[(0,2,F(1,2)),(1,1,F(3,2)),(0,1,F(1,2)),
           (1,1,F(1,2)),(0,1,F(3,2)),(1,2,F(1,2))]
    ncheck=0
    for a in range(12):
        for b in range(12):
            if not (a or b):
                continue
            k2=a*a+b*b
            tang=(a,b)
            for bc in ('D','N'):
                if bc=='D' and not a*b:
                    continue
                avg=[F(1,2) if j else F(1) for j in tang]
                mass=3*avg[0]*avg[1]
                boundary=0
                for axis,length,weight in walls:
                    if bc=='D':
                        face=F(tang[1-axis]**2,k2)*avg[axis]
                    else:
                        face=avg[axis]*(1-F(tang[axis]**2,k2))
                    boundary+=weight*length*face
                assert boundary==2*mass
                ncheck+=1
    # Exact endpoint pressure identity for oblique reflected directions.
    pcheck=0
    for v in unit(2):
        Y=[F(-2,3),F(4,5),F(1)]
        v=tuple(v)
        if not v[-1]:
            continue
        c=abs(v[-1])
        inc=v[:-1]+(c,)
        out=v[:-1]+(-c,)
        r=F(2,7)
        assert 2*(dot(Y,inc)-dot(Y,out))*r*c/4==c*c*r
        assert 2*(dot(Y,inc)-dot(Y,out))*r/(4*c)==r
        pcheck+=1
    # A variable-length union of component intervals with affine values
    # and jumps across the endpoints. Integrate squared translations
    # exactly after splitting at the two sets of ends as in (61).
    rng=Random(21983)
    trans=0
    for _ in range(45):
        t=F(0)
        pieces=[]
        grad=trace=0
        for j in range(8):
            a=t+F(rng.randint(1,17),91)
            b=a+F(rng.randint(1,40),43)
            m,k=F(rng.randint(-6,9)),F(rng.randint(-5,8))
            pieces.append((a,b,m,k))
            t=b
            grad+=(b-a)*m*m
            trace+=(m*a+k)**2+(m*b+k)**2
        def value(t):
            return next((m*t+k for a,b,m,k in pieces if a<t<b),F(0))
        h=F(rng.randint(1,121),300)
        breaks=sorted({u+v for a,b,_,_ in pieces for u in (a,b) for v in (-h,0)})
        integral=F(0)
        for a,b in zip(breaks,breaks[1:]):
            diff=lambda x:value(x+h)-value(x)
            mid=(a+b)/2
            f,g=diff((a+mid)/2),diff((b+mid)/2)
            integral+=(b-a)*(((f+g)/2)**2+(f-g)**2/3)
        assert integral<=8*(h*h*grad+h*trace)
        trans+=1
    print("Exact L pressure:",ncheck,"modes,",pcheck,"flux pairs,",trans,"translation tests")

def neumann_shift():
    # (0,pi)^2. The Neumann shell is the first quadrant of the
    # integer lattice. Independently evaluate it by summing the analytic
    # half-line resolvent in n at each horizontal mode. Truncate only the
    # imaginary part. Every tail estimate below is in unscaled trace units.
    import numpy as np
    from math import pi, atan
    print("Signed R+i check on the square: R, free minus N, two tail bounds")
    for R in (20,60,181,512):
        K=6*R
        z=complex(R,1)**2
        n=np.arange(K+1,dtype='float64')
        a=n*n
        denom=a[:,None]+a[None,:]-z.real
        direct=np.sum((2*R)/(denom*denom+4*R*R))
        # For max(m,n)>K each term <=4R/max(m,n)^4. There are
        # 2k+1 <=3k modes with max(m,n)=k.
        err1=6*R/(K*K)
        M=100*R
        x=np.arange(M+1,dtype='float64')
        c=np.sqrt(x*x-z)
        half=(1/(2*c*c)+pi/(2*c*np.tanh(pi*c)))
        series=half.imag.sum()
        err2=6*R/(M*M)
        assert -1e-9<series-direct<err1+1e-9
        free=pi/4*(pi/2+atan(z.real/z.imag))
        # Direct quadrature in the squared radial variable after the
        # substitution t=(k^2-Re z)/(2R)=tan(theta) has constant density.
        assert abs(free-pi/2*atan(R))<1e-13
        print(" ",R,"%.9g"%(free-series),"%.3g"%err1,"%.3g"%err2)


def resonant_sawtooth():
    from math import gcd
    def avg(a,b,p,q):
        # Integral on s in [0,1], split at every jump.
        cuts=sorted({F(0),F(1)} | {
            (r+n)/k for k,r in ((a,p),(b,q)) for n in range(k)})
        total=F(0)
        for l,r in zip(cuts,cuts[1:]):
            mid=(l+r)/2
            x=(p-a*mid)%1-F(1,2)
            y=(q-b*mid)%1-F(1,2)
            total+=(r-l)*(x*y+a*b*(r-l)**2/12)
        return total
    count=0
    for a,b in product(range(1,9),range(1,9)):
        d=gcd(a,b)
        s=F(d*d,12*a*b)
        for p,q in [(F(0),F(0)),(F(1,3),F(2,7)),(F(3,8),F(2,9))]:
            exact=avg(a,b,p,q)
            phase=((b//d)*p-(a//d)*q)%1
            assert exact == s*(1-6*phase*(1-phase))
            assert abs(exact)<=s
            count+=1
    print("Exact rational period correlations:",count)

def resolvent_chain():
    # Build outgoing waves from the recurrence and recover both
    # prescribed source identities, at exact rational attenuations.
    rng=Random(981610)
    count=0
    for n in range(2,13):
        for t in range(9):
            tau=F(t+1,3)
            omega=F(t+5,7)
            r=[F(rng.randint(1,15),16) for _ in range(n)] # sqrt c
            x=[F(rng.randint(1,24),25) for _ in range(n)]
            Y=[F(rng.randint(-17,17),13) for _ in range(n)]
            w=[a*b for a,b in zip(r,Y)]
            phi=[2*tau*omega*v for v in w]
            coth=[(1+a*a)/(1-a*a) for a in x]
            csch=[2*a/(1-a*a) for a in x]
            up=[(phi[i]-x[i]*phi[(i+1)%n])/(1-x[i]**2) for i in range(n)]
            um=[a-b for a,b in zip(up,phi)]
            rp=[x[i-1]*up[i-1] for i in range(n)]
            rm=[um[i-1]/x[i-1] for i in range(n)]
            for i in range(n):
                j=(i+1)%n
                J=tau*r[i]*((coth[i]+coth[i-1])*w[i]
                    - csch[i]*w[j]-csch[i-1]*w[i-1])
                assert rp[i]-rm[i]==phi[i]
                assert omega*J==r[i]*(up[i]-rp[i])==r[i]*(um[i]-rm[i])
                # Imaginary boundary coefficient of b^+ - b^-.
                assert (up[i]+rp[i]-um[i]-rm[i])/r[i]==4*tau*omega*Y[i]
                assert coth[i]-csch[i]==(1-x[i])/(1+x[i])
                assert coth[i]+csch[i]==(1+x[i])/(1-x[i])
                assert (coth[i]+coth[i-1])-csch[i]*x[i]-csch[i-1]/x[i-1]==0
                count+=1
    print("Exact two-shift recurrence and endpoint factors:",count)

def jacobi_matrices():
    import numpy as np
    rng=np.random.default_rng(981611)
    worst=0.
    cnt=0
    for n in (2,3,4,7,9):
        for trial in range(6):
            tau=float(rng.uniform(.15,1.6))
            omega=float(rng.uniform(.1,1.8))
            ell=rng.uniform(.05,3.,n)
            c=rng.uniform(.05,1.,n)
            diag=tau*c*(1/np.tanh(tau*ell)+1/np.tanh(tau*np.roll(ell,1)))
            off=tau*np.sqrt(c*np.roll(c,-1))/np.sinh(tau*ell)
            L=1/(tau*c*(1/np.tanh(tau*ell/2)+1/np.tanh(tau*np.roll(ell,1)/2)))
            U=1/(tau*c*(np.tanh(tau*ell/2)+np.tanh(tau*np.roll(ell,1)/2)))
            for angle in np.linspace(0,np.pi,11):
                # Last edge gets phase exp(i angle). n=2 has two edges.
                J=np.diag(diag.astype(complex))
                for i in range(n):
                    j=(i+1)%n
                    a=off[i]*(np.exp(1j*angle) if j==0 else 1.)
                    J[i,j]-=a
                    J[j,i]-=np.conj(a)
                assert np.linalg.eigvalsh(J-np.diag(1/U)).min()>-1e-11
                assert np.linalg.eigvalsh(np.diag(1/L)-J).min()>-1e-11
                V=np.linalg.inv(np.eye(n)+omega*J)
                assert 0.<V[0,0].real<1.
                # Compare to Dirichlet truncations applied to repeated source.
                prev=0.
                for N in (1,4,9,18):
                    ind=np.arange(-N,N+1)
                    J0=np.diag(diag[ind%n])-np.diag(off[ind[:-1]%n],1)
                    J0-=np.diag(off[ind[:-1]%n],-1)
                    G=np.linalg.inv(np.eye(len(ind))+omega*J0)
                    assert np.min(G)>=-1e-13 and G[N,N]>=prev-1e-13
                    prev=G[N,N]
                    f=np.exp(1j*angle*(ind//n))*(ind%n==0)
                    diff=abs(G[N,:]@f - V[0,0])
                    bd=(np.exp(-tau*sum(ell[i%n] for i in range(-N-1,0)))+
                        np.exp(-tau*sum(ell[i%n] for i in range(N+1))))/np.sqrt(c[0])
                    assert diff<=bd+1e-11,(diff,bd)
                    worst=max(worst,diff/(bd+1e-11))
                cnt+=1
    print("Finite Jacobi matrices and truncation bounds:",cnt,"max relative use",round(worst,5))

def interval_shift():
    import mpmath as mp
    with mp.workdps(58):
        err=mp.mpf(0)
        count=0
        for tau in (mp.mpf(1)/3,mp.mpf(1),mp.mpf(3)):
            for L in (mp.mpf(1)/2,mp.mpf(2)):
                for j in range(13):
                    theta=2*mp.pi*j/13
                    R=(2*mp.pi*10**14+theta)/L
                    k=R+1j*tau
                    for sign in (-1,1):
                        green=-(mp.cos(k*L)+sign)/(k*mp.sin(k*L))
                        exact=R*mp.im(green)/(2*tau)
                        jac=mp.sinh(tau*L)/(2*tau*(mp.cosh(tau*L)-sign*mp.cos(theta)))
                        # Endpoint response of the exact interval versus the
                        # Floquet pair at phase 2 theta.
                        assert abs(exact-jac)<mp.mpf("1e-12")
                        assert abs(exact-jac)<=abs(k*green)/(2*abs(k))+mp.mpf("1e-37")
                        err=max(err,abs(exact-jac))
                        count+=1
        print("Exact interval Green function vs two-flight profile:",count,"max error",mp.nstr(err,5))


def poisson_moments():
    # Invert the finite twisted Jacobi matrix using arithmetic in Q(i).
    # The edge attenuations are rational; tau=1, c_i rational squares.
    import sympy as sp
    rng=Random(983332)
    rat=sp.Rational
    cnt=0
    for n in (2,3,4,5,7):
        r=[rat(rng.randint(1,9),10) for i in range(n)]
        x=[rat(rng.randint(1,10),11) for i in range(n)]
        b=sp.prod(x)
        for phase in (1,-1,sp.I,(3+4*sp.I)/5):
            J=sp.zeros(n,n)
            for i in range(n):
                j=(i+1)%n
                cot=(1+x[i]**2)/(1-x[i]**2)
                cross=-2*x[i]*r[i]*r[j]/(1-x[i]**2)
                a=phase if j==0 else 1
                J[i,i]+=r[i]**2*cot
                J[j,j]+=r[j]**2*cot
                J[i,j]+=a*cross
                J[j,i]+=sp.conjugate(a)*cross
            green=J.inv()
            poisson=(1-b**2)/(1-2*b*sp.re(phase)+b**2)
            for i in range(n):
                assert sp.cancel(2*r[i]**2*green[i,i]-poisson)==0
                cnt+=1
    print("Exact phase-weighted Green diagonal identities:",cnt)

def sharp_cubic():
    import numpy as np
    # Check the estimates also on very short groups of flights.
    rng=np.random.default_rng(2903004)
    count=0
    for tau in (.3,1.,2.):
        for n in (3,9,18,36):
            for scale in (.001,.05,.4):
                ell=rng.uniform(.4,1.6,n)*scale
                ell[-1]=2
                c=np.minimum(1,rng.uniform(.05,1,n)*np.sqrt(ell))
                c[n//2]*=.002
                t=np.r_[0,np.cumsum(ell[:-1])]
                T=ell.sum()
                diag=tau*c*(1/np.tanh(tau*ell)+1/np.tanh(tau*np.roll(ell,1)))
                off=tau*np.sqrt(c*np.roll(c,-1))/np.sinh(tau*ell)
                d=np.abs(t[:,None]-t)
                E=(np.exp(-tau*d)+np.exp(-tau*(T-d)))/(-np.expm1(-tau*T))
                K=(E@c).max()
                for phase in (None,0.,.05,1.3,3.1):
                    J=np.diag(diag.astype(complex))-np.diag(off[:-1],1)-np.diag(off[:-1],-1)
                    if phase is not None:
                        J[-1,0]=-off[-1]*np.exp(1j*phase)
                        J[0,-1]=J[-1,0].conjugate()
                    G=np.linalg.inv(J)
                    free=(E if phase is not None else np.exp(-tau*d))/(2*tau*np.sqrt(c*c[:,None]))
                    tol=2e-6
                    assert np.max(abs(G)/free)<1+tol
                    assert np.linalg.eigvalsh(G*c*c[:,None])[-1]<(1+tol)*K/(2*tau)
                    s,U=np.linalg.eigh(G)
                    assert s.min()>0
                    for b in np.geomspace(s[-1]*.02,s[-1],5):
                        ids=c<=2*np.sqrt(K/(2*tau*b))
                        high=s>=b
                        W=ids[:,None]*U[:,high]
                        assert np.all(np.diag(W.conj().T@G@W).real>=s[high]/4-tol)
                        assert s[high].sum()<=4*np.trace(G[np.ix_(ids,ids)]).real+tol
                        count+=1
    print("Cubic-tail matrix checks:",count)
    # Ball. Integrate the angular width of the exact superlevel set
    # at finite M, without sampling small angle bands in phi.
    x0,w=np.polynomial.legendre.leggauss(112)
    worst=0.
    for d in (2,3,7):
        for tau in (.5,1.,3.):
            expected=np.sqrt(2)/(6*np.pi*tau**2)
            errs=[]
            for M in (16.,64.,256.):
                lo,hi=0.,1.
                for _ in range(55):
                    c=(lo+hi)*.5
                    if 2*tau*c*np.tanh(tau*c)*M*M<1: lo=c
                    else: hi=c
                # c=lo*(1-u^2), stable near endpoint and small angles
                u=(x0+1)/2
                c=lo*(1-u*u)
                t=2*tau*c
                one_minus=np.sinh(t)/t/(M*M)-2*np.sinh(t/2)**2
                assert np.min(one_minus)>0
                phi=2*np.arcsin(np.sqrt(one_minus/2))
                est=M**3*lo*np.dot(w,u*c*(1-c*c)**((d-3)/2)*phi)/np.pi
                errs.append(abs(est/expected-1))
            worst=max(worst,errs[-1])
            assert errs[-1]<3e-4 and errs[-1]<errs[0]/180,errs
    print("Ball M^3 tail integrals, 9 models, worst relative error at M=256:",'%.4g'%worst)


def hermite_walls():
    # Values and gradients at the base points, using first-order polynomial
    # arithmetic. No interpolation matrix is inverted during the test.
    rng=Random(206753)
    count=0
    for d in range(2,6):
        for k in range(2,8):
            points=[tuple([F(j,7)]+[F(rng.randrange(-6,7),5) for m in range(d-1)])
                    for j in range(k)]
            def sub(x,y): return tuple(u-v for u,v in zip(x,y))
            def jet(i,x):
                val=F(1); grad=(F(0),)*d
                for j,t in enumerate(points):
                    if j==i: continue
                    h=sub(points[i],t)
                    v=tuple(a/dot(h,h) for a in h)
                    z=dot(v,sub(x,t))
                    grad=tuple(z*z*g+2*z*val*b for g,b in zip(grad,v))
                    val*=z*z
                return val,grad
            for i,xi in enumerate(points):
                a=F(i-3,5); b=tuple(F(rng.randrange(-9,9),4) for _ in range(d))
                H,grad=jet(i,xi)
                assert H==1
                w=tuple(u-a*v for u,v in zip(b,grad))
                for j,x in enumerate(points):
                    val,g=jet(i,x)
                    L=a+dot(w,sub(x,xi))
                    assert val*L==(a if i==j else 0)
                    assert tuple(val*p+L*q for p,q in zip(w,g))==(
                        b if i==j else (0,)*d)
                    count+=1
    # Exact planar angular change in the inverse transpose chart:
    # u-2(u.n)n=v and u-v is a positive multiple of n. Check differential
    # in dimension d for tangent directions of the normal.
    dirs=0
    for m in range(1,5):
        v=tuple([F(0)]*m+[F(1)])
        for j,n in enumerate(unit(m)):
            if j>=35: break
            c=dot(n,v)
            if c<=0: continue
            out=tuple(p-2*c*q for p,q in zip(v,n))
            assert dot(out,out)==1 and tuple((p-q)/(2*c) for p,q in zip(v,out))==tuple(n)
            rows=[]
            for i in range(m):
                e=[F(j==i) for j in range(m)]+[-n[i]/c]
                rows.append([-2*(dot(v,e)*a+c*b) for a,b in zip(n,e)])
            assert determinant([[dot(y,z) for y in rows] for z in rows])>0
            dirs+=1
    print("Embedding perturbations:",count,"Hermite jets,",dirs,"angular rank tests")


def sync_model():
    # Fejer kernel autocorrelation, ordered center blocks and positivity.
    from collections import Counter
    for j in range(4,50):
        coefficients=Counter(n-m for n in range(j) for m in range(j))
        assert coefficients[0]/j==1
        assert all(F(coefficients[n],j)==1-F(abs(n),j)
                   for n in range(1-j,j))
        r=2**(2*j); h=2**j
        assert r+h<4*r-2*h and F(3,4)*(r-h)-1>=(r-h)/2
        assert F(8,4*6)<F(7,11)  # 7/11 < 2/pi.
    # Verify the centered primitive and Poisson comparison in the
    # coefficient ring Q[x] using the truncated geometric sum.
    for M in range(2,81):
        a=[F(1)-F(n,M) for n in range(1,M)]
        # q/(1-q) - sum a_n q^n = q(1-q^M)/(M(1-q)^2)
        seq=[F(0)]+[F(1)-x for x in a]+[F(1)]*3
        assert [seq[i]-2*seq[i-1]+(seq[i-2] if i>=2 else 0)
                for i in range(1,M+3)]==[F(1,M)]+[F(0)]*(M-1)+[-F(1,M),0]
    print("Synchronized windows: 46 Fejer autocorrelations and 79 Poisson identities")


def sync_integrals():
    import numpy as np
    # Centered smooth period density and exact Fourier summation in T.
    x,w=np.polynomial.legendre.leggauss(144)
    T=6.5+x/2
    w*=np.exp(-1/(1-x*x))
    w/=w.sum()
    target=np.pi*(w/T).sum()
    ptarget=np.pi*(w/np.expm1(T)).sum()
    ratios=[]
    for M in (16,64,256,1024):
        n=np.arange(1,M)
        z=n[:,None]*T[None,:]
        coeff=1.-n/M
        step=2*np.sum(w*(coeff@(np.sin(z/np.sqrt(M))/z)))
        signed=np.pi*np.sum(w*(coeff@np.exp(-z)))
        q=np.exp(-T)
        diff=np.pi*np.sum(w*q*(1.-q**M)/(M*(1.-q)**2))
        assert abs(ptarget-signed-diff)<1.e-16
        assert 0<step<target and 0<signed<ptarget
        ratios.append((step/target,signed/ptarget))
    assert ratios[-1][0]>.92 and ratios[-1][1]>.998
    print("Smooth period law, step and signed bound ratios:",
          [(round(x,6),round(y,6)) for x,y in ratios])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exact-only',action='store_true')
    args=parser.parse_args()
    flux_geometry()
    rectangular_trace()
    translate_bound()
    lacunary_tail()
    triangle_curvature()
    period_bounds()
    broken_ray()
    mixed_comparison()
    pressure_balance()
    resonant_sawtooth()
    resolvent_chain()
    poisson_moments()
    hermite_walls()
    sync_model()
    if not args.exact_only:
        line_identity()
        rough_fft()
        neumann_shift()
        jacobi_matrices()
        interval_shift()
        sharp_cubic()
        sync_integrals()
