"""Directed interval certificate on the dimensionless tilt gamma=m*theta."""
import argparse
import json
from decimal import Decimal, localcontext
from math import floor
from pathlib import Path
import numpy as np

NEG, POS = -np.inf, np.inf


def down(x):
    return np.nextafter(x, NEG)


def up(x):
    return np.nextafter(x, POS)


class I:
    __array_priority__ = 1000

    def __init__(self, lo, hi=None):
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = self.lo if hi is None else np.asarray(hi, dtype=np.float64)

    def __add__(self, value):
        b = lift(value)
        return I(down(self.lo+b.lo), up(self.hi+b.hi))

    __radd__ = __add__

    def __neg__(self):
        return I(-self.hi, -self.lo)

    def __sub__(self, value):
        return self + -lift(value)

    def __rsub__(self, value):
        return lift(value) + -self

    def __mul__(self, value):
        b = lift(value)
        x = self.lo*b.lo
        y = self.lo*b.hi
        z = self.hi*b.lo
        w = self.hi*b.hi
        return I(down(np.minimum(np.minimum(x,y),np.minimum(z,w))),
                 up(np.maximum(np.maximum(x,y),np.maximum(z,w))))

    __rmul__ = __mul__

    def reciprocal(self):
        if np.any((self.lo <= 0) & (self.hi >= 0)):
            raise ArithmeticError("reciprocal includes zero")
        return I(down(1/self.hi), up(1/self.lo))

    def __truediv__(self, value):
        return self*lift(value).reciprocal()

    def __rtruediv__(self, value):
        return self.reciprocal()*value

    def __pow__(self, n):
        if n == 0:
            return I(1)
        if n == 1:
            return self
        if n == 2:
            near = np.maximum(0, np.maximum(self.lo, -self.hi))
            far = np.maximum(np.abs(self.lo), np.abs(self.hi))
            return I(np.maximum(0,down(near*near)), up(far*far))
        return self**(n//2)*self**(n//2) * (self if n%2 else 1)

    def sqrt(self):
        if np.any(self.hi < 0):
            raise ArithmeticError("negative radicand")
        return I(np.maximum(0,down(np.sqrt(np.maximum(0,self.lo)))),
                 up(np.sqrt(np.maximum(0,self.hi))))

    def abs(self):
        return I(np.maximum(0,np.maximum(self.lo,-self.hi)),
                 np.maximum(-self.lo,self.hi))

    def exp(self):
        # For endpoints below -200, enclose by [0,exp(-200)]. For the
        # others use exp(|x|/256), a positive Taylor sum, and eight squares.
        if np.any(self.hi > 200):
            raise ArithmeticError("exponential overflow in certificate")
        def one(x):
            y=I(np.abs(np.maximum(x,-200)))/256
            term = total = I(1)
            for j in range(1,17):
                term = term*y/j
                total = total+term
            tail = 2*term*y/17
            total = I(total.lo,(total+tail).hi)
            for _ in range(8):
                total = total**2
            inv = total.reciprocal()
            return I(np.where(x < -200,0,np.where(x<0,inv.lo,total.lo)),
                     np.where(x<0,inv.hi,total.hi))
        return I(one(self.lo).lo, one(self.hi).hi)

    def log_scalar(self):
        def one(x):
            with localcontext() as ctx:
                ctx.prec=48
                return float(Decimal.from_float(float(x)).ln())
        # Decimal.ln is correctly rounded to 48 digits. The two adjacent
        # binary64 numbers on each side more than cover both conversions.
        return I(down(down(one(self.lo))),up(up(one(self.hi))))

    def sum(self):
        # Each binary64 sum uses at most n rounding operations. With n<=4096
        # the aggregate absolute error is <= 2*n*2^-52*sum(abs(summands)).
        n=self.lo.size
        if n>8192:
            raise ArithmeticError("sum length")
        mass=np.sum(np.maximum(np.abs(self.lo),np.abs(self.hi)))
        margin=up(4*n*2.0**-52*(mass+1))
        return I(down(np.sum(self.lo)-margin),up(np.sum(self.hi)+margin))


def lift(x):
    return x if isinstance(x,I) else I(x)


def dec(x):
    """Enclose a decimal mathematical constant supplied as a Python literal."""
    return I(down(float(x)),up(float(x)))


def lo(x):
    return I(lift(x).lo)


def hi(x):
    return I(lift(x).hi)


def imin(a,b):
    a,b=lift(a),lift(b)
    return I(np.minimum(a.lo,b.lo),np.minimum(a.hi,b.hi))


def imax(a,b):
    return -imin(-lift(a),-lift(b))


def require(b, msg):
    if not np.all(b):
        raise ArithmeticError(msg)


PI=I(3.14159265358979,3.14159265358980)
L=I(16)/5


def moments(g, m, cells):
    width=I(1)/cells
    grid=I(np.arange(6*cells))/cells
    position=I(np.maximum(0,(grid-1/m).lo),(grid+width).hi)
    logden=sum(((-a*g).exp() for a in range(5)),I(0)).log_scalar()
    logit=g*(1-position)-logden-I(0,(g/m).hi)
    # f(t) decreases with |t|. Enclose its two endpoint values separately.
    def v_at(z):
        r=(-I(z)).exp()
        return r/(1+r)**2
    az=logit.abs()
    v=I(v_at(az.hi).lo,v_at(az.lo).hi)
    mass=v.sum()*width
    midpoint=(position.lo+position.hi)/2
    weights=(v.lo+v.hi)/2
    anchor=float(weights@midpoint/weights.sum())
    mean=anchor+(v*(position-anchor)).sum()*width/mass
    centered=position-mean
    second=(v*centered**2).sum()*width
    third=(v*centered**3).sum()*width
    fourth=(v*centered**4).sum()*width
    return mass,second,third.abs(),fourth,I(np.max(v.hi))


def kernel(u,g):
    u=lift(u)
    result=I(np.full_like(u.hi, 50.0))
    if g.lo>0:
        result=1+(u/lo(g))**2
        result=I(result.lo,np.where(u.hi<=1.5,np.minimum(result.hi,50),result.hi))
    else:
        require(u.hi<=1.50000000001,"geometric-sum bound outside range")
    small=u.hi<=0.6
    safe=I(np.where(small,u.hi,0))
    cos_bound=1/(1-(dec(1.5)*safe)**2/2)**2
    return I(np.where(small,np.minimum(result.hi,cos_bound.hi),result.hi))


def certify(g0,g1,cells=256):
    g=I(g0,g1)
    m=I(max(305, floor(float((6*I(g0)**2).lo)))) if g0>=5 else I(305)
    v,w,third,fourth,vmax=moments(g,m,cells)
    V=lo(m*v)
    require(V.lo>10, "variance floor")
    p=I(np.arange(128)/128,np.arange(1,129)/128)
    terms=((1-p)**2+6*p*(1-p))/lo(v)+4*hi(third)*(1-p).sqrt()*p*p.sqrt()/(lo(v).sqrt()*lo(w)*lo(w).sqrt())+hi(fourth)*p**2/lo(w)**2
    C=hi(I(np.max(terms.hi))/m)
    D=hi(hi(fourth)/lo(w)+3*hi(w)/lo(v))
    ustar=hi(L/(m*lo(w)).sqrt())
    H=None if g0==0 else hi(4/I(g0)**2)
    if ustar.hi < .6:
        root_bound=13/(4*(1-(dec(1.5)*ustar)**2/2)**2)
        H=root_bound if H is None else imin(H,root_bound)
    require(H is not None, "no curvature bound on this cell")
    h=hi(H/(m*lo(w)))
    require(h.hi<1,"amplitude curvature")
    radmax=dec(4.526)  # > 3.2 sqrt(2)
    rr=I(np.arange(128),np.arange(1,129))*radmax/128
    area=(2*I(np.arange(128))+1)*(radmax/128)**2/2
    major=(area*((-lo(rr)**2/2+C*hi(rr)**4/24+h*hi(rr)**2/2+dec(.5)).exp())*(C.sqrt()*hi(rr)**3/6+C*hi(rr)**4/32)).sum()+h/(2*(1-h)**2)
    gaussian=2*(-L**2/2).exp()
    beta=I(2.5) if g0==0 else imin(I(2.5),2/I(g0))
    main=(-beta**2/(2*m*lo(w))).exp()
    c=lo(I(.5)-D*ustar**2/24)
    require(c.lo>0,"small frequency taper")
    rel=lo(1-L**2/(2*V))
    offset=hi(C.sqrt()*L**3/(6*V.sqrt()*rel))
    b=lo(L-offset)
    require(b.lo>0,"lateral phase")
    cphi=lo(c-h/2)
    require(cphi.lo>0,"kernel envelope")
    cx=dec(.41)*rel
    lateral=(PI/cphi).sqrt()*((-cx*b**2).exp()/(2*PI*cx*b)+V.sqrt()*(-dec(.9)*(V-L**2/2)).exp())
    P=kernel(ustar,g)
    close=dec(1.774)*P*(-c*L**2).exp()/(2*c*L)
    close+=2*P*m*(hi(v)*hi(w)).sqrt()*ustar*(-V/2).exp()
    if g0<.25:
        top=I(1.5)
        far_rate=lo(lo(v)-PI*vmax/top)
        far_pref=331*m**6
        far_degree=6
    else:
        top=hi(4/lo(v))
        far_rate=lo(lo(v)-PI*vmax/top)
        far_pref=8*PI*m**2*(hi(v)*hi(w)).sqrt()*(1+m/I(g0))**2
        far_degree=4
    require((m*far_rate).lo>far_degree,"global tail monotonicity")
    far=far_pref*(-m*far_rate).exp()
    require(ustar.hi<top.lo,"frequency split order")
    du=(top-ustar)/256
    ur=ustar+I(np.arange(256),np.arange(1,257))*du
    # Endpoint widths for the small-tilt last cell are exactly <=1.5.
    if g0<.25:
        ur=I(ur.lo,np.minimum(ur.hi,1.5))
    Pu=kernel(ur,g)
    abel=lo(v)-2*vmax/(lo(ur)*(1-top**2/(24*m**2)))
    taylor=lo(w)*lo(ur)**2*(I(.5)-D*hi(ur)**2/24)
    rate=lo(imax(abel,taylor))
    require((m*rate).lo>.5,"intermediate tail monotonicity")
    mid=(Pu*du*(dec(1.774)*(m*hi(w)).sqrt()*(-m*rate).exp()+
                 2*m*(hi(v)*hi(w)).sqrt()*(-V/2).exp())).sum()
    margin=main-major-gaussian-lateral-close-mid-far
    return [float(margin.lo),float(main.lo)]+[float(t.hi) for t in (major,gaussian,lateral,close,mid,far)]


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--step",type=int,default=32)
    ap.add_argument("--cells",type=int,default=256)
    ap.add_argument("--test",action="store_true")
    ap.add_argument("--record",type=Path)
    args=ap.parse_args()
    require(args.step>=1 and args.step & (args.step-1)==0, "use dyadic tilt endpoints")
    require(args.cells>0 and 6*args.cells<=8192, "spatial mesh size")
    require(not args.test or args.step==32, "sample indices use the default grid")
    indices=[0,7,31,64,95,160,222,271,333,420,511] if args.test else range(16*args.step)
    results=[]
    for i in indices:
        a,b=i/args.step,(i+1)/args.step
        row=certify(a,b,args.cells)
        if args.test:
            print(i,round(a,4),[round(x,6) for x in row],flush=True)
        require(np.isfinite(row).all() and row[0]>0, ("failed sign test",i,row))
        results.append((row[0],i,row))
    print("minimum",min(results),flush=True)
    if args.record:
        args.record.write_text(json.dumps({
            "scope":"sample only" if args.test else "complete",
            "tilt_denominator":args.step, "spatial_denominator":args.cells,
            "fields":["i","margin_lower","main_lower","core_upper","Gaussian_tail_upper",
                      "lateral_upper","close_upper","middle_upper","far_upper"],
            "cells":[[i,*row] for _,i,row in results]},indent=1)+"\n",encoding="utf-8")
