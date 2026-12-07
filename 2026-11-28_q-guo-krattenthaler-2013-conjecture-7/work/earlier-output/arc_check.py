"""Exact endpoint certificate for the scale-dependent minor-arc estimates.

Run: py -3 outputs/arc_check.py (standard library only, also works with -O).
Rates, widths, kernel bounds and orientation of the endpoint substitutions are
derived in the referee report. This program checks the numerical inequalities.
"""

from fractions import Fraction as F
from math import isqrt


GRID = 1 << 320
P = F("3.14159")   # lower pi bound
PI = F("3.14160")  # upper pi bound
M = F(50000)
S = M/123


def check(ok, message):
    if not ok:
        raise ArithmeticError(message)


def down(x):
    return F((x*GRID).__floor__(), GRID)


def up(x):
    return -down(-x)


def roots(x):
    x = F(x)
    u = isqrt(x.numerator*GRID**2 // x.denominator)
    return F(u, GRID), F(u+1, GRID)


def lo(x):
    return roots(x)[0]


def hi(x):
    return roots(x)[1]


def exp_interval(x):
    """Range-reduced positive Taylor series with geometric tail; directed squares."""
    x = F(x)
    y = abs(x)
    doubles = 0
    while y > F(1, 2):
        y /= 2
        doubles += 1
    term = total = F(1)
    for k in range(1, 27):
        term *= y/k
        total += term
    upper = total + term*y/27/(1-y/28)
    lower = total
    if x < 0:
        lower, upper = 1/upper, 1/lower
    lower, upper = down(lower), up(upper)
    for _ in range(doubles):
        lower, upper = down(lower**2), up(upper**2)
    return lower, upper


def el(x):
    return exp_interval(x)[0]


def eu(x):
    return exp_interval(x)[1]


def trig(x, odd=False):
    """Even and odd Taylor polynomials; the first omitted term brackets the tail."""
    x = F(x)
    check(0 <= x <= 3, "trigonometric argument")
    term = total = x if odd else F(1)
    for k in range(1, 14):
        n = 2*k + int(odd)
        term *= -x*x/((n-1)*n)
        total += term
    return down(total), up(total-term)


def cos_lo(x):
    return trig(x)[0]


def one_minus_cos(x):
    return 1-trig(x)[1]


def logistic_floor(x):
    odds = el(-x)
    return odds/(1+odds)**2


def T(c, z):
    return eu(-c*z*z)/(2*c*z)


def dec(x, upper):
    n = (x*10**9).__ceil__() if upper else (x*10**9).__floor__()
    return f"{n//10**9}.{n%10**9:09d}"


def budget(label, b0, cubic, kernel, gaussian, minor, goal):
    lower = b0-cubic-kernel-gaussian-sum(minor)
    check(lower > F(goal), label+" final margin")
    print(f"{label}: B0 >= {dec(b0,False)}, cubic <= {dec(cubic,True)}, "
          f"K curvature <= {dec(kernel,True)}, G <= {dec(gaussian,True)}, "
          f"off-U integral <= {dec(sum(minor),True)}, B > {dec(lower,False)}")


def common():
    def atan(x):
        a = sum((-1)**k*x**(2*k+1)/(2*k+1) for k in range(8))
        return a, a+x**17/17
    a, b = atan(F(1, 5)), atan(F(1, 239))
    check(P < 16*a[0]-4*b[1] and 16*a[1]-4*b[0] < PI, "Machin pi bounds")
    check(one_minus_cos(2)/4 > F(".35") and 2/PI**2 > F(".202"),
          "weighted pair exponents")
    check(P/2-PI**3/(48*8**2) > 1/F(".65"), "geometric sum for all M >= 8")
    check(hi(PI)/2 < F(".887") and 2*F(".887") == F("1.774"),
          "normalized circular Gaussian integral")
    check(F(16,3)**2/(P*F(".8")**5) < F("5.26")**2 and
          2*F(".8")**2 == F("1.28"), "two-dimensional moments")
    projected = trig(F("2.25"), odd=True)[0]/F("2.25")*cos_lo(F("1.125"))
    check(projected > 0 and 1/projected**2 < 45 < 50, "medium-frequency kernel")
    check(13/(4*cos_lo(F(".25"))**2) < F("3.47"), "small-angle kernel curvature")
    check(8*PI*hi(F("6.75"))*(F("2.25")+F(1,305**2))**2 < 331,
          "torus prefactor for m >= 305")
    for divisor, cut in [(123, 2500), (25, 100)]:
        inv_s = divisor/M
        val = 2*eu(1+inv_s)*(1+inv_s)**2
        check(val*cut < divisor**2 and (divisor != 123 or val < F("5.48") < F(123**2,2500)),
              "trial tilt at divisor "+str(divisor))


def small():
    q = 1/S
    A = 1+q  # upper bound on A/s
    check(S > 406 and F(".02")*S > 3 and F(".01")*S > 1,
          "physical cells and block endpoint rounding")
    u = F("3.89")
    tanh = (1-eu(-u))/(1+eu(-u))
    check(el(-q/2)*tanh > F(".95") and eu(q/2) < F("1.002"), "V")
    moment2 = P**2/3-2*eu(-u)*(u*u+2*u+2)
    norm = el(-q/4)*(lo(moment2)-q/2)
    check(norm > 0 and norm**2 > F("2.2"), "W_J, optimized center")
    # Finite alternative to pi^2/3: the even partial sum is a lower bound.
    whole = 4*sum(F((-1)**(k-1), k*k) for k in range(1,17))
    finite_norm = el(-q/4)*(lo(whole-2*eu(-u)*(u*u+2*u+2))-q/2)
    check(finite_norm > 0 and finite_norm**2 > F("2.2"), "finite logistic moment certificate")
    mean = (2*eu(F("-3.98"))*F("4.98")+2*(eu(q/2)-1)+eu(q/2)*q/2)/F(".95")
    check(mean < F(".21"), "signed first moment")
    d = F(".21")
    check(4*A**3 < F("4.04") and
          12*A**4+3*d*4*A**3+3*d*d*2*A**2+d**3*F("1.002") < F("15.2"),
          "W and centered M3 upper bounds")
    check(el(F("1.95")) > 7 and F(1,2)+(F("1.95")+d)/12 <= F(".68")
          and cos_lo(F(".34")) > F(".75") and 1/(6*F(".75")**3) < F(".396"),
          "small-s continuous logarithm C3")
    vtail = 2*eu(F("-7.79"))*A
    wtail = 2*eu(F("-7.79"))*((8+q)**2*A+2*(8+q)*A*A+2*A**3)
    check(vtail < F(".00085") and wtail < F(".069") and
          max(2*vtail/F(".95"),2*wtail/F("2.2")) < F(".064"), "near core tails")
    check(F(".936")*one_minus_cos(F(7,6))/F(7,6)**2-2/(F("2.2")*S) > F(".4"),
          "small-s near real damping including K")
    cubic = F("5.26")*F(".396")/F(4,3)*(1/lo(F(".95"))
             +F("15.2")/(F("2.2")*lo(F("2.2"))))/lo(S)
    kernel = 4/(F("1.28")*F("2.2")*S)
    gaussian = eu(-F(".95")*S/8)+eu(-F("2.2")*S/288)
    check(cubic+kernel < F(".447") and gaussian < F(".045"), "small-s near budgets")

    area = hi(F("1.002")*F("4.04"))
    pstrip = 1+(PI/F("7.79"))**2
    check(2*area*pstrip*(PI/F("7.79")-F(1,12)) < 2, "bad R strip width")
    close = F("1.774")*hi(F("4.04"))*pstrip*(
        T(F(".35")*F("2.2"), lo(S)/12)
        +T(F(".202")*F("2.2"), 2*lo(S)/F("7.81"))) + 2*S*eu(-F(".475")*S)
    check(close < F(".183"), "small-s close strip")
    check(F("3.99")*logistic_floor(2)*one_minus_cos(F(1,2)-F("2.21")/12) > F(".0205")
          and 2*area*(1+F(1,144))/12 < F(".35"), "lateral exponent and width")
    lateral = F(".35")*S*eu(-F(".0205")*S)
    check(lateral < F(".035"), "small-s lateral integral")
    check(F(".35")*F("7.79")*logistic_floor(F("3.9")) > F(".052")
          and F(".35")*F("3.99")*logistic_floor(2) > F(".145"), "two far exponents")
    check(2*area*(1+(PI/F("3.99"))**2)*PI/F("3.99") < F("5.4")
          and 8*PI*area*A**2 < 52, "two far prefactors")
    far1 = F("5.4")*S*eu(-F(".052")*S)
    far2 = 52*S**4*eu(-F(".145")*S)
    check(far1 < F(".000002") and far2 < F("4e-14"), "small-s far budgets")
    for power, rate in [(1,".475"), (1,".0205"), (1,".052"), (4,".145")]:
        check(S*F(rate) > power, "small-s monotonicity "+rate)
    budget("small s", el(-2/(F("2.2")*S)), cubic, kernel, gaussian,
           [close,lateral,far1,far2], ".28")


def large():
    v, w = F(".06"), F(".0054")
    check(eu(F("2.39")) < 11 and 2*F("2.39")/5-1/M > F(".95")
          and (1-(1+1/M)/11)*F(12,11) > F(".95") and 6-F(12,11) > F(".95"),
          "all MY window clipping cases")
    odds_low = 1/(5*eu(F("1.2")))
    check(odds_low/(1+odds_low)**2 > F(".053") and logistic_floor(2) > F(".053"),
          "variance floor for initial block")
    for count, nu in [(F(".95"), F(11,144)), (F("1.2"), F(".053"))]:
        b = count-1/M
        check(nu*b >= v and nu*(b**3-count/M**2)/12 >= w and b*M >= 8,
              "clipped block size, floor and variance")
    check(1/(6*cos_lo(F(".75"))**3) < F(".427")
          and F("5.26")*F(".427")/F(4,3) < F("1.69"), "large-s C3")
    check(one_minus_cos(F("1.5"))/F("1.5")**2 > F(".413")
          and F(".413")-F("3.47")/(2*w*M) > F(".4"), "large-s damping including K")
    cubic = F("1.69")*(1/lo(v)+6/lo(w))/lo(M)
    kernel = F("3.47")/(F("1.28")*w*M)
    gaussian = eu(-v*M/8)+eu(-w*M/72)
    check(cubic+kernel < F(".659") and gaussian < F(".024"), "large-s near budgets")
    check(F(7,8)*one_minus_cos(F(1,2)-F(1,21)) > F(".086")
          and 4*hi(F("6.75"))/6 < 2, "centered lateral strip")
    lateral = 2*M*eu(-F(".086")*v*M)
    z = lo(w*M)/6
    close = F("3.548")*(T(F(".35"),z)+T(F(".202"),2*z))
    mid = F("1.774")*50*hi(F("4.5")/w)*T(F(".202"),P*z)
    check(close < F(".138") and mid < F(".000237"), "two close-strip budgets")
    check(F("1.2")*F("1.5") < P and 2*50*hi(F("6.75"))*F("1.5") < 400,
          "medium strip extent and bad R term")
    bad_r = 400*M*eu(-v*M/2)
    check(F(".202")*w*F("1.5")**2 > F(".00245") and F(".35")*v > F(".00245"),
          "two far exponents")
    far = 331*M**6*eu(-F(".00245")*M)
    check(far < F("4e-23"), "large-s far budget")
    for power, rate in [(1,F(".086")*v),(1,v/2),(6,F(".00245"))]:
        check(rate*M > power, "large-s monotonicity")
    budget("large s", el(-25/(2*w*M)), cubic, kernel, gaussian,
           [lateral,close,mid,bad_r,far], ".13")


def center():
    m = 305
    n = 6*m
    gap = F("760.5")
    check((5*m*m-5*m+4)//2 == 231802 and F(5*m*m,2)-231802 == gap, "center degree")
    theta = F(".000012")
    a, b = el(-n*theta)/5, eu(n*theta)/5
    check(0 < a < b < 1 and a/(1+a)**2 > F(".135") and b/(1+b)**2 < F(".143"),
          "trial Bernoulli bounds")
    vl, vu = F(".135")*n, F(".143")*n
    wl, wu = vl*(n*n-1)/12, vu*(n*n-1)/12
    check(vl == F("247.05") and vu == F("261.69") and wl*theta > gap
          and F("1.0413e-5") < gap/wu < gap/wl < F("1.1031e-5"), "center saddle")
    b0 = el(-gap**2/(2*wl))
    check(b0 > F(".9958"), "center phase")
    check(F("1.13") < lo(wl)/(24*m) < hi(wu)/(24*m) < F("1.17")
          and F("10.52")/hi(vu) > F(".650")
          and el(-wu/(2*(24*m)**2)) > F(".505"), "old Gaussian budget")
    z = lo(wl)/n
    check(F("4.53") < z and hi(wu)/n < F("4.68")
          and F(1,2)+F(".004")/(4*F(".135")) < F(".51"), "new width and center")
    hcurv = F("3.47")*m*m
    check(hcurv/(2*wl) < F(".0024")
          and one_minus_cos(F("1.01"))/F("1.01")**2-F(".0024") > F(".4"),
          "center damping including K")
    c3 = 1/(6*cos_lo(F(".505"))**3)
    cubic = F("5.26")*c3/F(4,3)*(1/lo(vl)+F(".51")*n/lo(wl))
    kernel = hcurv/(F("1.28")*wl)
    gaussian = eu(-vl/8)+eu(-wl/(2*n*n))
    area = hi(vu*wu)
    strip = F("3.548")*(T(F(".35"),z)+T(F(".202"),2*z))+4*PI*area*eu(-vl/2)/n
    lateral = 4*area*eu(-F(".086")*vl)/n
    far = 331*m**6*eu(-F(".35")*vl)
    check(cubic+kernel < F(".1764") and gaussian < F(".000034"), "center near")
    check(strip < F(".000830") and lateral < F(".000000180") and far < F("8e-21")
          and strip+lateral+far < F(".000831"), "center off-U")
    budget("m=305, center", b0, cubic, kernel, gaussian, [strip,lateral,far], ".818")


if __name__ == "__main__":
    common()
    small()
    large()
    center()
    print("PASS")
