"""Interval certificate for all m >= M0 above the quadratic boundary.

Integer mass and logit grids enclose continuous intervals. All sign-budget
operations use fractions, with outward square roots and exponentials.
"""
from decimal import Decimal, localcontext, ROUND_FLOOR, ROUND_CEILING
from fractions import Fraction as F
from functools import lru_cache
from math import isqrt
import argparse

BINS, TILTS, LOGIT, MASS = 128, 32, 1024, 10**8
UNIT = 2 * BINS


def ceil(x):
    return -(-x.numerator // x.denominator)


def root_hi(x):
    scale = 10**12
    return F(isqrt(x.numerator*scale**2 // x.denominator)+1, scale)


def dec(x, rounding):
    with localcontext() as c:
        c.prec, c.rounding = 45, rounding
        return Decimal(x.numerator)/Decimal(x.denominator)


@lru_cache(maxsize=4096)
def exp_bounds(x):
    # Decimal.exp is correctly rounded to nearest, even when the operand
    # was rounded toward infinity. Bracket each endpoint by its neighbor.
    with localcontext() as c:
        c.prec = 45
        lo = dec(x, ROUND_FLOOR).exp().next_minus()
        hi = dec(x, ROUND_CEILING).exp().next_plus()
    return F(lo), F(hi)


def tail(x):
    assert x >= 0
    # The cap controls representation size only at the tested left endpoint.
    # Monotonicity is proved for the actual exponential.
    return exp_bounds(-min(x, 400))[1]


@lru_cache(maxsize=None)
def intercept(i):
    w = F(i, TILTS)
    if i == 0:
        alo = ahi = F(1, 5)
    else:
        p, q = exp_bounds(w), exp_bounds(-5*w)
        alo, ahi = (p[0]-1)/(1-q[0]), (p[1]-1)/(1-q[1])
    with localcontext() as c:
        c.prec = 40
        guess = int(dec(alo, ROUND_FLOOR).ln()*LOGIT)
    lo, hi = guess-2, guess+2
    assert exp_bounds(F(lo, LOGIT))[1] <= alo
    assert exp_bounds(F(hi, LOGIT))[0] >= ahi
    return lo, hi


@lru_cache(maxsize=None)
def mass_bounds(abs_logit):
    lo, hi = exp_bounds(-F(abs_logit, LOGIT))
    a = MASS*lo/(1+lo)**2
    b = MASS*min(hi, F(1))/(1+min(hi, F(1)))**2
    return int(a), ceil(b)


@lru_cache(maxsize=None)
def sigmoid_upper(logit):
    lo, _ = exp_bounds(-F(logit, LOGIT))
    return ceil(MASS/(1+lo))


def degree_bound(i, m):
    # Upper bound on t/m^2 at the left endpoint. The mean along the count
    # constraint decreases with tilt, so this covers the complete bin.
    L, U = intercept(i)
    extra = ceil(F(i*LOGIT,TILTS*m))
    total = 0
    for b in range(6*BINS):
        if b<BINS:
            a = -L + ceil(F(i*(b+1)*LOGIT,TILTS*BINS)) + extra
            dist = BINS-b
        else:
            a = U - i*b*LOGIT//(TILTS*BINS) + extra
            dist = b+1-BINS
        total += (2*m*dist+BINS)*sigmoid_upper(a)
    return F(total,2*m*BINS**2*MASS)


def shape(i, m):
    """Per-unit-m moment enclosures, uniformly for this entire tilt bin."""
    L, U = intercept(i)[0], intercept(i+1)[1]
    # LOGIT is divisible by neither all grid products nor all m. Round out.
    extra = ceil(F((i+1)*LOGIT, TILTS*m))
    lows, highs = [], []
    for b in range(6*BINS):
        low = L - ceil(F((i+1)*(b+1)*LOGIT, TILTS*BINS)) - extra
        high = U - i*b*LOGIT//(TILTS*BINS) + extra
        lows.append(mass_bounds(max(abs(low), abs(high)))[0])
        highs.append(mass_bounds(max(0, low, -high))[1])
    total = sum(lows)
    axis = [2*b+1 for b in range(6*BINS)]
    a = (sum(l*y for l,y in zip(lows,axis)) + total//2)//total
    signed = sum(l*(y-a) for l,y in zip(lows,axis))
    uncertainty = sum((h-l)*abs(y-a) for l,h,y in zip(lows,highs,axis))
    pad = ceil(2 + F(UNIT,m) + F(abs(signed)+uncertainty,total))
    ds = [abs(y-a) for y in axis]
    den = MASS*BINS
    v, V = F(total,den), F(sum(highs),den)
    w = F(sum(l*max(0,d-pad)**2 for l,d in zip(lows,ds)), den*UNIT**2)
    W = F(sum(h*(d+pad)**2 for h,d in zip(highs,ds)), den*UNIT**2)
    M4 = F(sum(h*(d+pad)**4 for h,d in zip(highs,ds)), den*UNIT**4)
    # Contiguous sub-blocks of increasing lower weight. Reject gaps explicitly.
    blocks = []
    for level in range(1,17):
        selected = [j for j,l in enumerate(lows) if 64*l >= level*MASS]
        if not selected:
            continue
        assert selected[-1]-selected[0]+1 == len(selected)
        length = F(len(selected), BINS)
        small = length-F(1,m)
        if small > F(1,m):
            blocks.append((F(33,1000*64)*small*(small**2-F(1,m*m)), 3/length))
    return v,V,w,W,M4,highs,ds,pad,blocks


def budget(i, m):
    u = F(i,TILTS)
    scale = max(u,F(1))
    v,V,w,W,M4,highs,ds,pad,blocks = shape(i,m)
    assert w>0
    l, h = F(7,10), scale/4   # phi-width = h/m
    H = min(4/u**2,F(4)) if u else F(4)
    # H=4m^2 when u<1 since h=1/4 and projection costs cos(3/8)^(-2).
    beta = min(F(5,2), 2/u) if u else F(5,2)
    angles = [(l+h*F(d+pad,UNIT)) for d in ds]
    D2 = min(1-F(p,MASS)*min(4,U**2) for p,U in zip(highs,angles))
    assert D2 > 0
    rho = max(l*l+6*h*h*W/v, h*h*M4/w) + 2*h*h*root_hi(M4/v)
    c = 1-rho/12-H/(m*w)
    assert c>0
    S4 = 3/v+M4/w**2
    local = ((3/(16*D2**2*c**3)+F(1,4))*S4+H/(2*c*c*w)
             + beta*root_hi(S4/(2*w)))/m
    phase = beta**2/(2*m*w)
    gauss = tail(m*v*l*l/2)+tail(m*w*h*h/2)
    real = v-W*h*h/2
    arg = h**3*root_hi(W*M4)/(6*real)
    assert 0<=arg<l and real>0
    def kernel(g):
        bounds = []
        if u:
            bounds.append(1+(g/u)**2)
        if g<=F(3,5):
            bounds.append(F(196,100))
        elif g<=1:
            bounds.append(F(27))
        return min(bounds)
    lateral_rate = real*F(47,100)*(l-arg)**2
    assert m*lateral_rate>1
    lateral = 2*m*root_hi(V*W)*h*kernel(h)*tail(m*lateral_rate)
    def layer(g):
        return sum(a*min(g,cut)**2 for a,cut in blocks)
    end = 4*scale if u>=F(1,4) else F(1)
    strips = ceil((end-h)/(scale/24))
    dx = (end-h)/strips
    mid = 0
    for j in range(strips):
        g = h+j*dx
        # Both lower bounds are valid for every point of this strip.
        rate = max(layer(g), g*g*(w/2-(M4/24+W*W/(8*v))*(g+dx)**2))
        assert m*rate>F(1,2) and m*v/2>1
        mid += dx*kernel(g+dx)*(F(1774,1000)*root_hi(m*W)*tail(m*rate)
                                +2*m*root_hi(V*W)*tail(m*v/2))
    high_rate = max(layer(end),v-F(22,7)/(4*end))
    if u>=F(1,4):
        prefactor = F(44,7)*m**2*root_hi(V*W)*(1+(F(22,7)*m/u)**2)
    else:
        prefactor = 331*m**6
    assert m*high_rate>6
    high = prefactor*tail(m*high_rate)
    return tuple(map(F,(phase,local,gauss,lateral,mid,high)))


def main():
    if not __debug__:
        raise RuntimeError("Run without Python -O so every certificate check is active")
    parser = argparse.ArgumentParser()
    parser.add_argument("m",type=int,nargs="?",default=305)
    args = parser.parse_args()
    assert args.m>=300
    cap = degree_bound(14*TILTS,args.m)
    assert cap<F(1,100)
    checked = 0
    worst = (F(1),None,None)
    for i in range(14*TILTS):
        d = degree_bound(i,args.m)
        if d<=F(1,100):
            continue
        actual = max(args.m, int(11/d)+1)
        errors = budget(i,actual)
        checked += 1
        margin = 1-sum(errors)
        if margin < worst[0]:
            worst = margin,(i,actual),errors
    margin,which,errors = worst
    print("tilt-14 degree upper bound, active bins, skipped bins:",
          float(cap),checked,14*TILTS-checked)
    print("m, (tilt bin, local m), lower margin:",args.m, which, float(margin))
    print("phase, near, truncation, lateral, middle, high:",*[float(x) for x in errors])
    if margin<=0:
        raise SystemExit("Candidate fails the uniform budget")
    if args.m==305:
        assert margin>F(14,100)


if __name__=="__main__":
    main()
