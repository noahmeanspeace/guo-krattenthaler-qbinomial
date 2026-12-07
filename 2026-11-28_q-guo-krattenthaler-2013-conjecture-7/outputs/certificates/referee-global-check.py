"""Independent all-cell replay. Run: py -3 work/referee-global-check.py

Standard library. All intervals have integer endpoints in units of 2^-100.
Exp uses an outward recurrent table on a mesh of 1/4096. The saddle intercept
is bracketed by bisection on this same table. No binary floats or logarithms.
"""

from bisect import bisect_left
from fractions import Fraction as F
from math import isqrt

B = 1 << 100
G = 4096


def ceildiv(a,b):
    return -((-a)//b)


class Box:
    __slots__ = ("l","h")

    def __init__(self,l,h):
        self.l, self.h = l,h

    def __add__(self,b):
        b = num(b)
        return Box(self.l+b.l,self.h+b.h)

    __radd__ = __add__

    def __neg__(self):
        return Box(-self.h,-self.l)

    def __sub__(self,b):
        return self + -num(b)

    def __rsub__(self,b):
        return num(b) + -self

    def __mul__(self,b):
        b = num(b)
        values = (self.l*b.l,self.l*b.h,self.h*b.l,self.h*b.h)
        return Box(min(values)//B,ceildiv(max(values),B))

    __rmul__ = __mul__

    def inv(self):
        if self.l <= 0 <= self.h:
            raise ArithmeticError("zero in denominator")
        return Box(B*B//self.h,ceildiv(B*B,self.l))

    def __truediv__(self,b):
        return self*num(b).inv()

    def __rtruediv__(self,b):
        return num(b)*self.inv()

    def __pow__(self,n):
        if n%2:
            return Box(self.l**n//B**(n-1), ceildiv(self.h**n,B**(n-1)))
        near,far = absbox(self).l,absbox(self).h
        return Box(near**n//B**(n-1),ceildiv(far**n,B**(n-1)))


def num(x):
    if isinstance(x,Box):
        return x
    if isinstance(x,int):
        return Box(x*B,x*B)
    f = F(x)
    return Box(f.numerator*B//f.denominator,ceildiv(f.numerator*B,f.denominator))


def absbox(x):
    return Box(max(0,x.l,-x.h),max(x.h,-x.l))


def lb(x):
    return Box(x.l,x.l)


def ub(x):
    return Box(x.h,x.h)


def sqrt(x):
    x = num(x)
    if x.l<0:
        raise ArithmeticError("sqrt domain")
    return Box(isqrt(B*x.l), isqrt(B*x.h)+1)


def require(cond,reason):
    if not cond:
        raise ArithmeticError(reason)


def exp_table():
    z = F(1,G)
    term = total = F(1)
    for i in range(1,10):
        term *= -z/i
        total += term
    factor = Box(num(total).l,num(total-term).h)
    low,high = [B],[B]
    for _ in range(70*G):
        low.append(low[-1]*factor.l//B)
        high.append(ceildiv(high[-1]*factor.h,B))
    return low,high


LOW,HIGH = exp_table()


def exp_endpoint(a):
    k,r = divmod(abs(a)*G,B)
    if k >= len(LOW)-1:
        require(a<0,"positive exp cutoff")
        return Box(0,HIGH[-1])
    value = Box(LOW[k+bool(r)], HIGH[k])
    return value.inv() if a>0 else value


def exp(x):
    return Box(exp_endpoint(x.l).l,exp_endpoint(x.h).h)


def logden(g):
    # Find integers l,h with exp(-l/G) >= 1/sum >= exp(-h/G).
    q = sum((exp(-k*g) for k in range(5)),num(0)).inv()
    l = bisect_left(range(3*G),-q.h,key=lambda k:-LOW[k])-1
    h = bisect_left(range(3*G),-q.l,key=lambda k:-HIGH[k])
    require(0 <= l < h < 3*G,"log-sum bracket")
    return Box(l*(B//G),h*(B//G))


def moments(g,m):
    den = logden(g)
    rows = []
    for i in range(1536):
        x = Box(max(0,i*(B//256)-ceildiv(B,m)),(i+1)*(B//256))
        t = absbox(g*(1-x)-den-Box(0,ceildiv(g.h,m)))
        odds = exp(-t)
        # Variance is increasing as a function of odds on [0,1].
        a,b = lb(odds),ub(odds)
        v = Box((a/(1+a)**2).l,(b/(1+b)**2).h)
        rows.append((x,v))
    mass = sum(v for x,v in rows)/256
    # Select an arbitrary dyadic anchor, then enclose the correction rigorously.
    weight = sum(v.l+v.h for x,v in rows)
    anchor = sum((x.l+x.h)*(v.l+v.h) for x,v in rows)//(2*weight)
    a = Box(anchor,anchor)
    center = a+sum(v*(x-a) for x,v in rows)/(256*mass)
    powers = [sum(v*(x-center)**n for x,v in rows)/256 for n in (2,3,4)]
    return mass,powers[0],absbox(powers[1]),powers[2],Box(0,max(v.h for x,v in rows))


L = num("3.2")
PI = Box(num("3.14159").l,num("3.14160").h)


def kernel(u,g):
    upper = []
    if g.l:
        upper.append((1+(ub(u)/lb(g))**2).h)
    if u.h <= 3*B//2:
        upper.append(50*B)
    if u.h <= 3*B//5:
        upper.append(((1-(num("1.5")*ub(u))**2/2)**2).inv().h)
    require(upper,"no kernel bound")
    return Box(0,min(upper))


def cell(i):
    g = Box(i*(B//32),(i+1)*(B//32))
    m = max(305,6*i*i//1024) if i>=160 else 305
    v,w,t,f,vmax = moments(g,m)
    vl,wl,V = lb(v),lb(w),m*lb(v)
    directional = []
    for k in range(128):
        p = Box(k*(B//128),(k+1)*(B//128))
        directional.append((((1-p)**2+6*p*(1-p))/vl+
                    4*ub(t)*sqrt(1-p)*p*sqrt(p)/(sqrt(vl)*wl*sqrt(wl))+
                    ub(f)*p**2/wl**2).h)
    C = ub(Box(0,max(directional))/m)
    D = ub(ub(f)/wl+3*ub(w)/vl)
    U = ub(L/sqrt(m*wl))
    H = []
    if g.l:
        H.append((4/lb(g)**2).h)
    if U.h <= 3*B//5:
        H.append((13/(4*(1-(num("1.5")*U)**2/2)**2)).h)
    h = ub(Box(0,min(H))/(m*wl))
    require(h.h<B and V.l>10*B and U.h<3*m*B,"core fit and curvature")
    radius = num("4.526")
    core = h/(2*(1-h)**2)
    for k in range(128):
        a,b = lb(radius*k/128),ub(radius*(k+1)/128)
        area = (2*k+1)*(radius/128)**2/2
        core += area*exp(num(".5")-a**2/2+C*b**4/24+h*b**2/2)*(sqrt(C)*b**3/6+C*b**4/32)
    phase = num("2.5") if not g.l else Box(0,min(num("2.5").h,(2/lb(g)).h))
    main = exp(-phase**2/(2*m*wl))
    gaussian = 2*exp(-L**2/2)
    c = lb(num(".5")-D*U**2/24)
    rel = lb(1-L**2/(2*V))
    b = lb(L-sqrt(C)*L**3/(6*sqrt(V)*rel))
    cp = lb(c-h/2)
    cx = num(".41")*rel
    require(min(c.l,rel.l,b.l,cp.l)>0,"lateral and taper")
    lateral = sqrt(PI/cp)*(exp(-cx*b**2)/(2*PI*cx*b)+sqrt(V)*exp(-num(".9")*(V-L**2/2)))
    area = sqrt(ub(v)*ub(w))
    small_r = 2*m*area*exp(-V/2)
    close = kernel(U,g)*(num("1.774")*exp(-c*L**2)/(2*c*L)+U*small_r)
    if i<8:
        top, pref, degree = num("1.5"),num(331*m**6),6
    else:
        top, pref, degree = ub(4/vl),8*PI*m**2*area*(1+m/lb(g))**2,4
    far_rate = lb(vl-PI*vmax/top)
    require(m*far_rate.l>degree*B and U.h<top.l and top.h<3*m*B,"far monotonicity and order")
    far = pref*exp(-m*far_rate)
    width = (top-U)/256
    mid = num(0)
    for k in range(256):
        a,b = lb(U+k*width),ub(U+(k+1)*width)
        b = Box(min(b.h,top.h),min(b.h,top.h))
        abel = vl-2*vmax/(a*(1-top**2/(24*m*m)))
        tapered = wl*a**2*(num(".5")-D*b**2/24)
        rate = Box(max(0,abel.l,tapered.l),max(0,abel.l,tapered.l))
        require(m*rate.l>B//2,"middle monotonicity")
        mid += width*kernel(b,g)*(num("1.774")*sqrt(m*ub(w))*exp(-m*rate)+small_r)
    margin = main-core-gaussian-lateral-close-mid-far
    require(margin.l>0,"nonpositive cell "+str(i))
    return margin.l


def preflight():
    # Tau bound for 5 <= gamma <= 16 and m >= 305. Odd alternating sum
    # bounds the first Fermionic integral from above, log(2) < 7/10.
    integral = sum(F((-1)**(k-1),k*k) for k in range(1,10))
    scale = F(16,305)
    require(exp(num(5)).l>100*B and exp(num(".7")).l>2*B,"elementary exp bounds")
    require((1+F(100,99)/(1-scale))*(integral+F(7,10)*scale)<F(9,5),"tau bound")
    require(exp(num(-5)).h+exp(num("-.007")).h<B,"midpoint intercept displacement")
    midpoint = 2*exp(num(".007")+num(F(1,19)))*num(integral+F(7,380))
    require(midpoint.h<num("1.8").l,"manuscript midpoint tau bound")
    require(F(9,5*16**2)<F(1,100) and F(11)*5/9>6,"tilt and size cutoffs")
    require(F("4.526")**2>2*F("3.2")**2,"disk contains the core square")
    # A rational upper Taylor bound on cos(1.5) proves both circle constants.
    x = F(3,2)
    term = total = F(1)
    for k in range(1,5):
        term *= -x*x/((2*k-1)*(2*k))
        total += term
    require(1-total>max(F(".9"), F(".41")*x*x),"lateral circle constants")


if __name__ == "__main__":
    preflight()
    rows = [(cell(i),i) for i in range(512)]
    smallest,i = min(rows)
    whole, rest = divmod(smallest*10**9//B,10**9)
    print("512 cells, minimum lower margin (rounded down):",
          f"{whole}.{rest:09d}", "cell",i)
