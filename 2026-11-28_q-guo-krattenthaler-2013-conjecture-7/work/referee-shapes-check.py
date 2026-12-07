"""Independent fixed-point check of all 512 x 1536 shape cells in uniform.py."""
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from math import factorial, isfinite
from pathlib import Path
import sys

import uniform as target

S = 10**58
C = 256
ONE = (S, S)


def upper(a, b):
    return -(-a//b)


def point(x):
    x = F(x)*S
    return x.numerator//x.denominator, upper(x.numerator, x.denominator)


def times(a, b):
    products = (a[0]*b[0], a[0]*b[1], a[1]*b[0], a[1]*b[1])
    return min(products)//S, upper(max(products), S)


def divide(a, b):
    assert b[0] > 0
    return times(a, (S*S//b[1], upper(S*S, b[0])))


@lru_cache(None)
def expo(x):
    y = abs(F(x))/256
    assert y < 1
    term = total = F(1)
    for j in range(1, 21):
        term *= y/j
        total += term
    b = point(total)[0], point(total+2*term*y/21)[1]
    for _ in range(8):
        b = times(b, b)
    return divide(ONE, b) if x < 0 else b


@lru_cache(None)
def progression(g):
    # Bounds for exp(g*(1-k/C)), k=0,...,6C, all exact integer operations.
    term = expo(g)
    ratio = expo(-g/C)
    seq = [term]
    for _ in range(6*C):
        term = times(term, ratio)
        seq.append(term)
    return seq


def shape(i, m, anchor):
    gs = (F(i,32), F(i+1,32))
    seq = [progression(g) for g in gs]
    pad = [expo(g/m) for g in gs]
    # D is decreasing. Use D(g0).hi and D(g1).lo, independently.
    denom = (sum(expo(-j*gs[1])[0] for j in range(5)),
             sum(expo(-j*gs[0])[1] for j in range(5)))
    lower_scale = divide(expo(-gs[1]/m), denom)[0]
    anchor_box = point(anchor)
    cells = []
    mass = [0, 0]
    moment1 = [0, 0]
    for k in range(6*C):
        l = max(0, k*m-C)
        loc = (l*S//(C*m), upper((k+1)*S,C))
        # Sign of 1-position decides which tilt endpoint gives the extremum.
        t = int(k+1>C)
        odds_lo = seq[t][k+1][0]*lower_scale//S
        t = int(l<=C*m)
        arg_hi = (expo(gs[t]) if k*m<C else times(seq[t][k],pad[t]))[1]
        odds_hi = upper(arg_hi*S, denom[0])
        assert 0 < odds_lo <= odds_hi
        def val(z):
            return z*S*S//(S+z)**2, upper(z*S*S,(S+z)**2)
        vl, vu = val(odds_lo), val(odds_hi)
        v = min(vl[0],vu[0]), S//4 if odds_lo<=S<=odds_hi else max(vl[1],vu[1])
        cells.append((loc,v))
        prod = times(v,(loc[0]-anchor_box[1],loc[1]-anchor_box[0]))
        for t in (0,1):
            mass[t] += v[t]
            moment1[t] += prod[t]
    avg = divide(moment1, mass)
    center = anchor_box[0]+avg[0], anchor_box[1]+avg[1]
    accum = [[0,0] for _ in range(3)]
    for loc, v in cells:
        l,h = loc[0]-center[1],loc[1]-center[0]
        n,f = max(0,l,-h), max(-l,h)
        for a, (lb,ub,p) in zip(accum,((n,f,2),(l,h,3),(n,f,4))):
            power = lb**p//S**(p-1), upper(ub**p,S**(p-1))
            prod = times(v,power)
            a[0] += prod[0]
            a[1] += prod[1]
    a = accum[1]
    accum[1] = max(0,a[0],-a[1]),max(-a[0],a[1])
    return [(F(l,C*S),F(h,C*S)) for l,h in [mass]+accum], F(max(v[1] for _,v in cells),S)


def recorded(frame,event,result):
    if event=="return" and frame.f_code is target.moments.__code__:
        recorded.anchor = frame.f_locals["anchor"]


def main():
    digest = sha256(Path(target.__file__).read_bytes()).hexdigest()
    print("uniform.py SHA256",digest, flush=True)
    endpoint = 2*(F(22,7)**2/12+F(7,10)/38)/(1-F(7,1000)-F(1,19))
    assert sum(F(5)**j/factorial(j) for j in range(16))>148
    assert sum(F(7,10)**j/factorial(j) for j in range(6))>2
    assert endpoint<F(9,5)
    print("1.8 envelope:",endpoint, flush=True)
    for i in range(512):
        g=target.I(i/32,(i+1)/32)
        m=max(305,int((6*target.I(i/32)**2).lo)) if i>=160 else 305
        sys.setprofile(recorded)
        try:
            actual=target.moments(g,target.I(m),C)
        finally:
            sys.setprofile(None)
        ref, vmax=shape(i,m,recorded.anchor)
        for j,((l,h),q) in enumerate(zip(ref,actual)):
            assert isfinite(float(q.lo)) and isfinite(float(q.hi))
            assert F(float(q.lo))<=l<=h<=F(float(q.hi)),(i,j,l,h,q.lo,q.hi)
        assert vmax<=F(float(actual[4].hi)), i
    print("512 bins, 786432 spatial cells: all four moment enclosures and v_max passed")


if __name__=="__main__":
    main()
