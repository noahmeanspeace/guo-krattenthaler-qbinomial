"""Rational certificate for central-window.md; run with Python 3."""
from fractions import Fraction as F
from math import isqrt

M, X, D = 305, 50, 10**12
step = F(1, 100*X)
lo = 1 + step + step**2/2
hi = lo + step**3/(6*(1-step))
down = lambda x: x.numerator // x.denominator
up = lambda x: -down(-x)
el, eu = [D], [D]
for _ in range(600*X):
    el.append(el[-1] * lo.numerator // lo.denominator)
    eu.append(-(-eu[-1] * hi.numerator // hi.denominator))


def odds(i, lower):
    num, den = (el, eu) if lower else (eu, el)
    return F(num[5*i*X], sum(den[j*i*X] for j in range(5)))


def check_bin(i, j):
    amin, amax = odds(i, True), odds(j, False)
    lower, upper, pmax = [], [], []
    for k in range(6*X):
        # e^(1/305) <= 305/304
        l = amin * F(304*D, 305*eu[j*(k+1)])
        u = amax * F(305*D, 304*el[i*k])
        f = lambda z: z/(1+z)**2
        lower.append(down(D*min(f(l), f(u))))
        upper.append(up(D*(F(1,4) if l<=1<=u else max(f(l), f(u)))))
        pmax.append(up(D*u/(1+u)))

    def moments(a, length):
        a = a[:length*X]
        return (F(sum(a), D*X),
                F(sum((2*k+1)*v for k,v in enumerate(a)), 2*D*X**2),
                F(sum((3*k*k+3*k+1)*v for k,v in enumerate(a)), 3*D*X**3))

    v, y, _ = moments(lower, 6)
    vmax, ymax, _ = moments(upper, 6)
    assert v >= F(60,100)
    assert y/vmax - F(1,2*M) >= F(12,10)
    assert ymax/v <= F(48,10)
    for length, floor in [(3,F(28,100)), (4,F(52,100)), (6,F(78,100))]:
        mass, first, second = moments(lower, length)
        assert second-first**2/mass-F(length,48*M**2) >= floor
    assert min(lower[:3*X]) >= F(65,1000)*D
    if j<=10:
        assert min(lower) >= F(105,1000)*D
    if i==j:
        return moments(pmax,6)[1] - F(1,2)


for i in range(100):
    check_bin(i,i+1)
for i, cap in [(10,F(22613,10000)), (50,F(6999,5000)), (100,F(3837,5000))]:
    tau = check_bin(i,i)
    assert tau < cap
    print("gamma", F(i,100), "tau/m^2 upper (rounded up)", F(up(10000*tau),10000))


def rootlo(a):
    a = F(a)
    return F(isqrt(a.numerator*10**16//a.denominator),10**8)


def expneg(x):
    # Positive Taylor partial sum for exp(x), inverted.
    term = total = F(1)
    for n in range(1, 121):
        term *= x/n
        total += term
    return 1/total


def tail(c, z):
    return expneg(c*z*z)/(2*c*z)


m = F(M)
V, W = F(3,5), F(78,100)
z = rootlo(W*m)/6
c, e = F(35,100), F(202,1000)
errors = {
    "near": F(526,100)*F(35,100)*F(3,4)
            *(1/rootlo(V)+F(48,10)/rootlo(W))/rootlo(m)
            +F(347,100)/(F(128,100)*W*m),
    "Gaussian tail": expneg(V*m/8)+expneg(W*m/72),
    "close strips": F(3548,1000)*(tail(c,z)+tail(e,2*z)),
    "4m strip": F(1774,1000)*50*3*tail(e,rootlo(F(52,100)*m)/2),
    "3m strip": F(1774,1000)*50*F(41,10)*tail(e,F(78,100)*rootlo(F(28,100)*m)),
    "small resultant": 300*m*expneg(V*m/2),
    "lateral": 2*m*expneg(F(86,1000)*V*m),
    "outer middle": 65030*m*expneg(F(6825,100000)*m),
    "far": 331*m**6*expneg(F(22,100)*m),
}
main = 1-F(49,2)/(W*m)
margin = main-sum(errors.values())
for name, value in errors.items():
    print(name, "upper x 1000000:", up(10**6*value))
print("main lower x 1000000:", down(10**6*main))
print("margin lower x 1000000:", down(10**6*margin))
assert margin > F(57407,10**6)
