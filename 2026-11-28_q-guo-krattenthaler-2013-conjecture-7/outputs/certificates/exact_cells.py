"""All 512 tilt cells, with exact integer enclosures (Python standard library).

Run: python exact_cells.py
For a per-cell certificate: python exact_cells.py --csv cells.csv
Every lower endpoint is an integer divided by 2**128. No floating point,
NumPy or platform elementary functions enter the certificate.
"""
import argparse
import csv
import json
from fractions import Fraction
from functools import lru_cache
from math import isqrt

Q = 1 << 128
F = 1 << 32                  # exponential argument grid
TICK = Q // F
SITES = 256                  # per unit of the spatial coordinate
ANGLES = 128
SHELLS = 128
STRIPS = 256

def updiv(x, y):
    return -((-x)//y)

def rational(a, b=1):
    return Box(a*Q//b, updiv(a*Q,b))

class Box:
    __slots__ = ('l','h')
    def __init__(self,l,h):
        self.l,self.h=l,h
    def __add__(self,b):
        b=number(b)
        return Box(self.l+b.l,self.h+b.h)
    __radd__=__add__
    def __neg__(self):return Box(-self.h,-self.l)
    def __sub__(self,b):return self+-number(b)
    def __rsub__(self,b):return number(b)+-self
    def __mul__(self,b):
        b=number(b)
        if self.l>=0 and b.l>=0:
            return Box(self.l*b.l//Q,updiv(self.h*b.h,Q))
        products=(self.l*b.l,self.l*b.h,self.h*b.l,self.h*b.h)
        return Box(min(products)//Q,updiv(max(products),Q))
    __rmul__=__mul__
    def __truediv__(self,b):
        b=number(b)
        if b.l<=0:raise ArithmeticError('divisor is not strictly positive')
        return self*Box(Q*Q//b.h,updiv(Q*Q,b.l))
    def __rtruediv__(self,b):return number(b)/self
    def __pow__(self,n):
        if n==2:
            a=abs(self)
            return a*a
        if n==3:return self**2*self
        if n==4:return (self**2)**2
        if n==6:return (self**2)**3
        raise ValueError(n)
    def __abs__(self):
        return Box(max(0,self.l,-self.h),max(abs(self.l),abs(self.h)))
    def sqrt(self):
        if self.l<0:raise ArithmeticError('negative radicand')
        return Box(isqrt(self.l*Q),isqrt(self.h*Q)+1)
    def lo(self):return point(self.l)
    def hi(self):return point(self.h)

def point(x):return Box(x,x)

@lru_cache(maxsize=None)
def constant(x):
    a=Fraction(x)
    return rational(a.numerator,a.denominator)

def number(x):return x if isinstance(x,Box) else constant(x)

def minbox(a,b):return Box(min(a.l,b.l),min(a.h,b.h))
def maxbox(a,b):return Box(max(a.l,b.l),max(a.h,b.h))

def verify(test,why):
    if not test:raise ArithmeticError(why)

def powers_table(j):
    """Bounds on exp(-k/256**j), all unsigned byte digits k."""
    t=Fraction(-1,256**j)
    term=total=Fraction(1)
    for n in range(1,51):
        term*=t/n
        total+=term
    upper=total
    lower=total+term*t/51
    unit=Box(lower.numerator*Q//lower.denominator,
             updiv(upper.numerator*Q,upper.denominator))
    table=[number(1)]
    for _ in range(255):
        table.append(table[-1]*unit)
    return table

TABLES=[powers_table(j) for j in range(5)]

def negexp_grid(n):
    """exp(-n/2**32), n a nonnegative integer. exp(-128)<2**-128."""
    if n>=128*F:return Box(0,1)
    a=b=Q
    for tab in reversed(TABLES):
        d=n&255
        if d:
            u=tab[d]
            a=a*u.l//Q
            b=updiv(b*u.h,Q)
        n>>=8
        if not n:break
    return Box(a,b)

def negexp_point(x):
    return Box(negexp_grid(updiv(x,TICK)).l,negexp_grid(x//TICK).h)

def exp_point(x):
    if x<=0:return negexp_point(-x)
    u=negexp_point(x)
    return 1/u

def expbox(x):
    x=number(x)
    return Box(exp_point(x.l).l,exp_point(x.h).h)

def logsum(x):
    """For 1<=x<=5, invert exp(-u) by two one-sided monotone searches."""
    verify(x.l>=Q and x.h<=5*Q,'logsum domain')
    a,b=0,2*F
    while a+1<b:
        k=(a+b)//2
        if x.l*negexp_grid(k).l>=Q*Q:a=k
        else:b=k
    lower=a
    a,b=0,2*F
    while a+1<b:
        k=(a+b)//2
        if x.h*negexp_grid(k).h<=Q*Q:b=k
        else:a=k
    return Box(lower*TICK,b*TICK)

def variance_at(x):
    r=negexp_point(x)
    # f(r)=r/(1+r)^2 increases on [0,1]. Direct rational endpoint evaluation.
    return Box(r.l*Q**2//(Q+r.l)**2,updiv(r.h*Q**2,(Q+r.h)**2))

def spatial(g,m):
    shift=logsum(sum(expbox(-j*g) for j in range(5)))
    uncertain=Box(0,(g/m).h)
    data=[]
    for j in range(6*SITES):
        y=Box(max(0,j*Q//SITES-updiv(Q,m)),(j+1)*Q//SITES)
        z=abs(g*(1-y)-shift-uncertain)
        v=Box(variance_at(z.h).l,variance_at(z.l).h)
        data.append((v,y))
    # The anchor can be any real number. Choose one lattice point by an
    # exact ratio of the midpoint weights and positions.
    den=sum(v.l+v.h for v,y in data)
    ref=point(sum((v.l+v.h)*(y.l+y.h) for v,y in data)//(2*den))
    mass=sum(v for v,y in data)/SITES
    center=ref+sum(v*(y-ref) for v,y in data)/(SITES*mass)
    moments=[number(0) for _ in range(3)]
    for v,y in data:
        d=y-center
        sq=d**2
        moments[0]+=v*sq
        moments[1]+=v*(sq*d)
        moments[2]+=v*sq**2
    return (mass,moments[0]/SITES,abs(moments[1]/SITES),
            moments[2]/SITES,point(max(v.h for v,y in data)))

PI=Box(constant('3.14159265358979').l,constant('3.14159265358980').h)
def arctan_pair(d):
    t=Fraction(1,d)
    total=sum((-1)**j*t**(2*j+1)/(2*j+1) for j in range(20))
    return total,total+t**41/41

atan5,atan239=arctan_pair(5),arctan_pair(239)
verify(Fraction(PI.l,Q)<16*atan5[0]-4*atan239[1] and
       16*atan5[1]-4*atan239[0]<Fraction(PI.h,Q),'Machin pi enclosure')
L=rational(16,5)
R=constant('4.526')
ONE=number(1)
TWO=number(2)
HALF=rational(1,2)
verify((R**2).l>(2*L**2).h,'radial cover')
ANGLES_DATA=[]
for j in range(ANGLES):
    p=Box(j*Q//ANGLES,(j+1)*Q//ANGLES)
    q=1-p
    ANGLES_DATA.append((q**2+6*p*q,4*q.sqrt()*p*p.sqrt(),p**2))
SHELL_DATA=[]
for j in range(SHELLS):
    left=(R*j/SHELLS).lo()
    right=(R*(j+1)/SHELLS).hi()
    area=(2*j+1)*(R/SHELLS)**2/2
    SHELL_DATA.append((left**2/2,right**2/2,right**3/6,right**4/24,right**4/32,area))

def amplitude(u,g0):
    bounds=[]
    if g0.l>0:bounds.append(1+(u/g0)**2)
    if u.h<=3*Q//2:bounds.append(number(50))
    if 5*u.h<=3*Q:
        bounds.append(1/(1-(3*u/2)**2/2)**2)
    verify(bool(bounds),'no valid amplitude bound')
    return point(min(x.h for x in bounds))

NAMES=('main','major','gaussian','lateral','close','middle','far')

def certify(i):
    verify(0<=i<512,'bad tilt index')
    g=Box(i*Q//32,(i+1)*Q//32)
    g0=g.lo()
    # floor of a lower outward enclosure, also valid at exact integer boundaries.
    m=max(305,updiv(6*i*i,1024)-1) if i>=160 else 305
    v,w,third,fourth,vmax=spatial(g,m)
    vl,wl=v.lo(),w.lo()
    V=(m*vl).lo()
    verify(V.l>10*Q,'variance')
    direction=(1/vl,third.hi()/(vl.sqrt()*wl*wl.sqrt()),fourth.hi()/wl**2)
    C=(point(max((a*direction[0]+b*direction[1]+c*direction[2]).h
                 for a,b,c in ANGLES_DATA))/m).hi()
    D=(fourth.hi()/wl+3*w.hi()/vl).hi()
    star=(L/(m*wl).sqrt()).hi()
    curvature=[]
    if i:curvature.append(4/g0**2)
    if 5*star.h<3*Q:curvature.append(13/(4*(1-(3*star/2)**2/2)**2))
    verify(bool(curvature),'no applicable curvature estimate')
    h=(point(min(x.h for x in curvature))/(m*wl)).hi()
    verify(h.h<Q,'curvature ratio')
    rootC=C.sqrt()
    major=sum(area*expbox(-r2lo+C*r4a+h*r2hi+HALF)*(rootC*r3+C*r4b)
              for r2lo,r2hi,r3,r4a,r4b,area in SHELL_DATA)+h/(2*(1-h)**2)
    gaussian=2*expbox(-L**2/2)
    beta=minbox(rational(5,2),2/g0) if i else rational(5,2)
    main=expbox(-beta**2/(2*m*wl))
    c=(HALF-D*star**2/24).lo()
    rel=(1-L**2/(2*V)).lo()
    verify(c.l>0 and rel.l>0,'small-frequency damping')
    offset=(rootC*L**3/(6*V.sqrt()*rel)).hi()
    b=(L-offset).lo()
    cphi=(c-h/2).lo()
    verify(b.l>0 and cphi.l>0,'lateral radius')
    cx=constant('.41')*rel
    lateral=(PI/cphi).sqrt()*(expbox(-cx*b**2)/(2*PI*cx*b)+V.sqrt()*expbox(-constant('.9')*(V-L**2/2)))
    P=amplitude(star,g0)
    vw=(v.hi()*w.hi()).sqrt()
    close=constant('1.774')*P*expbox(-c*L**2)/(2*c*L)+2*P*m*vw*star*expbox(-V/2)
    if i<8:
        top=rational(3,2)
        pref=number(331*m**6)
        degree=6
    else:
        top=(4/vl).hi()
        pref=8*PI*m**2*vw*(1+m/g0)**2
        degree=4
    far_rate=(vl-PI*vmax/top).lo()
    verify(m*far_rate.l>degree*Q,'far monotonicity')
    far=pref*expbox(-m*far_rate)
    verify(star.h<top.l and top.h<m*PI.l,'frequency radii')
    verify(L.h<(PI*V.sqrt()).l,'count-frequency core lies inside the torus')
    if i<8:
        # On the actual rank range theta >= 4/(9*m_actual**2).
        pref_ratio=8*PI*(rational(27,4)).sqrt()*(rational(9,4)+rational(1,m*m))**2
        verify(pref_ratio.h<331*Q,'small-tilt polynomial prefactor')
    # Exact convex combinations of the two radius points. Thus there is
    # no endpoint drift or reliance on a tolerance at u=1.5.
    width=(top-star)/STRIPS
    sin_correction=1-top**2/(24*m*m)
    verify(sin_correction.l>0,'sine bound')
    middle=number(0)
    gaussian_pref=constant('1.774')*(m*w.hi()).sqrt()
    flat=2*m*vw*expbox(-V/2)
    for n in range(STRIPS):
        left=point(((STRIPS-n)*star.l+n*top.l)//STRIPS)
        right=point(updiv((STRIPS-n-1)*star.h+(n+1)*top.h,STRIPS))
        taylor=wl*left**2*(HALF-D*right**2/24)
        abel=vl-2*vmax/(left*sin_correction)
        rate=maxbox(taylor,abel).lo()
        verify(2*m*rate.l>Q,'middle monotonicity')
        middle+=width*amplitude(right,g0)*(gaussian_pref*expbox(-m*rate)+flat)
    errors=(major,gaussian,lateral,close,middle,far)
    return m,main.l-sum(a.h for a in errors),(main.l,*(a.h for a in errors))

def decimal_text(k,places,lower):
    unit=10**places
    t=k*unit//Q if lower else updiv(k*unit,Q)
    return ('-' if t<0 else '')+str(abs(t)//unit)+'.'+str(abs(t)%unit).zfill(places)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csv',help='optional exact endpoint numerators, denominator 2**128')
    ap.add_argument('--compare',help='also check all directed budgets against the published uniform.json')
    ap.add_argument('--first',type=int,default=0)
    ap.add_argument('--last',type=int,default=511,help='inclusive')
    args=ap.parse_args()
    verify(0<=args.first<=args.last<512,'cell range')
    rows=[]
    for j in range(args.first,args.last+1):
        m,margin,budget=certify(j)
        verify(margin>0,f'nonpositive margin in cell {j}')
        rows.append((j,m,margin,*budget))
    if args.compare:
        with open(args.compare,encoding='utf-8-sig') as f:
            doc=json.load(f,parse_float=Fraction)
        verify(doc['scope']=='complete' and doc['tilt_denominator']==32 and
               doc['spatial_denominator']==256 and len(doc['cells'])==512,'reference grid')
        largest=Fraction(0)
        for i,m,*bounds in rows:
            ref=doc['cells'][i]
            verify(ref[0]==i and len(ref)==9,'reference cell index and width')
            differences=[Fraction(t,Q)-u for t,u in zip(bounds,ref[1:])]
            verify(all(d<=0 for d in differences[:2]) and
                   all(d>=0 for d in differences[2:]),f'budget direction in cell {i}')
            largest=max(largest,-differences[0])
        print('All reference budgets bracketed. Largest margin difference <',
              decimal_text(updiv(largest.numerator*Q,largest.denominator)+1,12,False))
    if args.csv:
        with open(args.csv,'w',encoding='ascii',newline='') as f:
            out=csv.writer(f)
            out.writerow(('i','mass_floor','margin_lower',*NAMES))
            out.writerows(rows)
    j,m,margin,*budget=min(rows,key=lambda row:row[2])
    print(f'{len(rows)} cells passed; minimum lower bound {decimal_text(margin,12,True)} at i={j} (m0={m})')
    print('gamma endpoints',Fraction(j,32),Fraction(j+1,32))
    for n,(name,t) in enumerate(zip(NAMES,budget)):
        print(name,decimal_text(t,12,n==0))
    print('exact lower numerator',margin,'denominator',Q)

if __name__=='__main__':
    main()
