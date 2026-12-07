"""Rigorous scaled Fourier cells. Standard Python 3. Run: python tilt-cells.py"""
from decimal import Decimal, getcontext, ROUND_FLOOR, ROUND_CEILING
from functools import lru_cache
from math import isqrt
import argparse

getcontext().prec = 75
S = 10**30

def ceil_div(a, b):
    return -((-a)//b)

class I:
    """Integer endpoints in units 1/S; operations round outward."""
    __slots__ = ('l','h')
    def __init__(self,l,h):
        self.l,self.h=l,h
    def __add__(self,b):
        b=val(b)
        return I(self.l+b.l,self.h+b.h)
    __radd__=__add__
    def __neg__(self): return I(-self.h,-self.l)
    def __sub__(self,b): return self+-val(b)
    def __rsub__(self,b): return val(b)+-self
    def __mul__(self,b):
        b=val(b)
        z=(self.l*b.l,self.l*b.h,self.h*b.l,self.h*b.h)
        return I(min(z)//S,ceil_div(max(z),S))
    __rmul__=__mul__
    def __truediv__(self,b):
        b=val(b)
        if b.l<=0: raise ArithmeticError('nonpositive divisor enclosure')
        return self*I(S*S//b.h,ceil_div(S*S,b.l))
    def __rtruediv__(self,b): return val(b)/self
    def __pow__(self,n):
        if n==0:return val(1)
        if n==1:return self
        if n==2:
            a=abs(self)
            return a*a
        if n==3:return self**2*self
        if n==4:return (self**2)**2
        raise ValueError(n)
    def __abs__(self):
        return I(max(0,self.l,-self.h),max(abs(self.l),abs(self.h)))
    def lo(self):return I(self.l,self.l)
    def hi(self):return I(self.h,self.h)
    def sqrt(self):
        if self.l<0:raise ArithmeticError('sqrt domain')
        return I(isqrt(self.l*S),isqrt(self.h*S)+1)
    def exp(self):return I(exp_end(self.l)[0],exp_end(self.h)[1])

@lru_cache(maxsize=20000)
def exp_end(x):
    # Decimal.exp is correctly rounded. Enclose by adjacent decimals
    # and convert their exact integer ratios without decimal multiplication.
    z=(Decimal(x)/Decimal(S)).exp()
    a,b=z.next_minus().as_integer_ratio()
    c,d=z.next_plus().as_integer_ratio()
    return a*S//b,ceil_div(c*S,d)

def val(x):
    if isinstance(x,I):return x
    if isinstance(x,int):return I(S*x,S*x)
    a,b=Decimal(x).as_integer_ratio()
    return I(a*S//b,ceil_div(a*S,b))
def box(a,b):return I(val(a).l,val(b).h)
def minimum(a,b):return I(min(a.l,b.l),min(a.h,b.h))
def maximum(a,b):return I(max(a.l,b.l),max(a.h,b.h))
def fmt(a):return f'[{Decimal(a.l)/S:.10f}, {Decimal(a.h)/S:.10f}]'

M=305
ONE=val(1)
PI=box('3.141592653589793238462643383279','3.141592653589793238462643383280')
NB=900
PHASE_BINS=180
DY=val('.05')

def logistic_variance(p):
    f=lambda x: x*(1-x)
    low=min(f(p.lo()).l,f(p.hi()).l)
    high=val('.25').h if p.l<=S//2<=p.h else max(f(p.lo()).h,f(p.hi()).h)
    return I(low,high)

def odds(g):
    return (g.exp()-1)/(1-(-5*g).exp())

def moments(g0,g1,m0):
    L=box(odds(g0)*(-g1/m0).exp(),odds(g1))
    dx=val(6)/NB
    # Enclose floor(ms)/m on each interval in s. These bins have exact
    # integration mass dx for every m, even when m is not a multiple of NB.
    data=[]
    for b in range(NB):
        y=box(maximum(val(0),b*dx-ONE/m0),(b+1)*dx)
        p=ONE/(1+(box(g0,g1)*y).exp()/L)
        data.append((y,p,logistic_variance(p)))
    mean=lambda it: dx*sum(it)
    a=mean(v for y,p,v in data)
    anchor=val('1.15')
    center=anchor+mean(v*(y-anchor) for y,p,v in data)/a
    vd=[(v,y-center) for y,p,v in data]
    w=mean(v*D**2 for v,D in vd)
    ref=I((center.l+center.h)//2,(center.l+center.h)//2)
    wr=mean(v*(y-ref)**2 for y,p,v in data)-a*(center-ref)**2
    w=I(max(w.l,wr.l),min(w.h,wr.h))
    m3=mean(v*abs(D)**3 for v,D in vd)
    rank=mean(y*p for y,p,v in data)-val('.5')+box(0,ONE/(2*m0))
    Ls=[min(v.l for _,_,v in data[b:b+NB//PHASE_BINS]) for b in range(0,NB,NB//PHASE_BINS)]
    return a,w,m3,vd,Ls,rank

@lru_cache(maxsize=None)
def pair_kernel(n):
    # Angular bin [n*DY,(n+1)*DY]; lower bound 1-cos for each separation.
    dx=val(6)/PHASE_BINS
    y=box(n*DY,(n+1)*DY)
    out=[]
    for b in range(1,PHASE_BINS):
        z=y*box(maximum(val(0),(b-1)*dx-ONE/M),(b+1)*dx+ONE/M)
        # Distance of an interval to the nearest multiple of 2pi.
        mid=(z.l+z.h)//2
        q=mid//(2*PI.l)
        # This includes the nearest multiple to the midpoint (even up to y=50);
        # floor with the lower value of pi can move it by at most one.
        assert (abs(mid)*(PI.h-PI.l)) < 2*PI.l*PI.l
        dist=min(abs(z-2*j*PI).l for j in range(max(0,q-1),q+3))
        u=I(min(dist,2*S),min(dist,2*S))
        out.append((u**2/2-u**4/24).l)
    return out

def verify(g0,g1,m0=M):
    a,w,m3,vd,weights,rank=moments(g0,g1,m0)
    # Rounded-to-grid core boundary, in y=m*phi; it also starts the first strip.
    target=val('2.65')/(m0*w.lo()).sqrt()
    start=max(1,ceil_div(target.h,DY.l))
    H=start*DY
    A=val('.57')
    dx=val(6)/NB
    qq0=qq2=qq1=s3=s4=omit=val(0)
    for v,D in vd:
        b=1/a+D**2/w
        omit=maximum(omit,v*b/(2*m0))
        q=minimum(val('.5'),(A+H*abs(D).hi())**2/24).hi()
        qq0+=v*q
        qq2+=v*q*D**2
        qq1+=v*q*D
        s3+=v*(1-2*v)*b*b.sqrt()
        s4+=v**2*b**2
    c=(val('.5')-maximum(dx*qq0/a,dx*qq2/w)-abs(dx*qq1)/(a*w).sqrt()).lo()
    rho=(a-w*H**2/2).lo()
    if c.l<=0 or rho.l<=0: return None
    delta=m3*H**3/(6*rho)
    l=(A-delta).lo()
    if l.l<=0:return None
    B0=(-2/(m0*w*g0**2)).exp()
    K=1+(H/g0)**2
    f=2*(c-omit.hi())
    if f.l<=0:return None
    tel=K*dx*(val('1.6')*s3/(6*val(m0).sqrt()*f**2*f.sqrt())
                                           +3*s4/(8*m0*f**3))
    ker=K*2/(m0*w*g0**2)
    gau=(-m0*a*A**2/2).exp()+(-m0*w*H**2/2).exp()
    k035=val('.35')
    if (val('1.4')*m0*rho).l < S: return None
    lat=2*H*(a*w).sqrt()*K*((-k035*m0*rho*l**2).exp()/(PI*2*k035*rho*l)
                                +m0*(-val('1.4')*m0*rho).exp())
    end=ceil_div((4/a.lo()).h,DY.l)
    Y=end*DY
    corr=[sum(u*v for u,v in zip(weights,weights[b:])) for b in range(1,PHASE_BINS)]
    med=val(0)
    for n in range(start,end):
        kernel=pair_kernel(n)
        # corr uses raw weights at scale S**2 and kernel at S.
        low=sum(v*h for v,h in zip(corr,kernel))*36//(S*PHASE_BINS**2*a.h)
        # On this strip sin(y/(2m)) >= .98*y/(2m) if Y/(2m0)<=.3.
        if Y.h<=int(6*S//10)*m0:
            low=max(low,(a.lo()-val(1)/(val('1.96')*(n*DY))).l)
        L=I(low,low)
        if 2*m0*low < S:return None
        med+=DY*(1+(((n+1)*DY)/g0)**2)*(-m0*L).exp()
    med*=val('1.774')*(m0*w).sqrt()
    if (m0*a/2).l<S or (val('.8')*m0*a).l<4*S:return None
    med+=2*m0*(a*w).sqrt()*Y*(1+(Y/g0)**2)*(-m0*a/2).exp()
    far=2*PI*m0**2*(a*w).sqrt()*(1+(PI*m0/g0)**2)*(-val('.8')*m0*a).exp()
    terms=[B0,tel,ker,gau,lat,med,far]
    return B0-sum(terms[1:]),terms,rank

def endpoint(g,m=M):
    # Fixed integer m only. Direct discrete fugacity bisection.
    def count(L):
        return sum(L/(L+t) for t in table)
    table=[(g*j/m).exp() for j in range(6*m)]
    lo=(odds(g)*(-g/m).exp()).l
    hi=odds(g).h
    for _ in range(65):
        mid=(lo+hi)//2
        total=count(I(mid,mid))
        if total.h<m*S:lo=mid
        elif total.l>m*S:hi=mid
        else:break
    L=I(lo,hi)
    return sum(j*L/(L+t) for j,t in enumerate(table))-m*(m-1)//2

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--start',type=int,default=100,help='gamma times 100')
    ap.add_argument('--stop',type=int,default=300,help='gamma times 100')
    ap.add_argument('--step',type=int,default=2)
    ap.add_argument('--m0',type=int,default=M)
    args=ap.parse_args()
    if not (100<=args.start<args.stop and args.step>=1 and args.m0>=M):raise ValueError('invalid cell parameters')
    worst=None
    for k in range(args.start,args.stop,args.step):
        z=verify(val(k)/100,val(min(args.stop,k+args.step))/100,args.m0)
        if z is None or z[0].l<=0:
            raise ArithmeticError(f'inconclusive cell {k}/100, {None if z is None else fmt(z[0])}')
        if worst is None or z[0].l<worst[0]:worst=(z[0].l,k,z)
    _,k,z=worst
    print('covered m >=',args.m0,'gamma hundredths',args.start,args.stop,'step',args.step,'worst left endpoint',k)
    print('B lower',fmt(z[0].lo()),'terms B0 lower and errors upper', [fmt(t.lo() if i==0 else t.hi()) for i,t in enumerate(z[1])])
    for g in (args.start,args.stop):
        print('rank at m0, gamma hundredths',g,fmt(endpoint(val(g)/100,args.m0)))
