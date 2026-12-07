"""Exact numerical certificate for the independent analytic referee report.

Run: py -3 outputs/analytic_check.py
Python 3.8+, standard library. No input files, floating point, or saddle samples.
All displayed decimals are rounded outward. A failed check exits nonzero, even
under -O. The analytic implications and the band theorem are given in the text.
"""

from fractions import Fraction as F
from math import isqrt


def check(label, condition):
    if not condition:
        raise ArithmeticError(label)


def sqrt_bounds(x):
    """Bracket sqrt(x) in a decimal interval by Euclidean division and isqrt."""
    x = F(x)
    scale = 10**18
    lo = isqrt(x.numerator * scale**2 // x.denominator)
    return F(lo, scale), F(lo + 1, scale)


def root(x):
    return sqrt_bounds(x)[0]


def exp_bounds(x):
    """For x >= 0, use a positive Taylor sum on [0,1] and a geometric tail."""
    x = F(x)
    pieces = max(1, -(-x.numerator // x.denominator))
    y = x / pieces
    term = total = F(1)
    for k in range(1, 25):
        term *= y / k
        total += term
    tail = term * y / 25 / (1 - y / 26)
    return total**pieces, (total + tail)**pieces


def cos_bounds(x):
    """Alternating terms through degree 10 and degree 8 (0 <= x <= 1)."""
    x = F(x)
    check("cos argument", 0 <= x <= 1)
    term = total = F(1)
    for k in range(1, 6):
        term *= -x*x / ((2*k-1)*(2*k))
        total += term
    return total, total - term


def atan_bounds(x):
    """Alternating arctangent series, sums with 8 and 9 terms."""
    x = F(x)
    lo = sum((-1)**k * x**(2*k+1) / (2*k+1) for k in range(8))
    return lo, lo + x**17 / 17


def outward(x, places, upper):
    scale = 10**places
    q = x * scale
    n = -(-q.numerator // q.denominator) if upper else q.numerator // q.denominator
    return f"{n // scale}.{n % scale:0{places}d}"


M_MIN = 4 * 10**10
M_MAIN = 10**14
K = 6 * 10**14
NU = F(11, 144)
SCALE_S = F(".9433")
V1, W1 = F(".3628"), F(".682")
V2, W2 = F(".01658"), F(".000065")
M3 = F(193)
CUBIC = F("5.26")
WIDTH1, WIDTH2 = F("30.66"), F(24)
FAR1, FAR2 = F(".0000345"), F(".00000000538")
PI_LO, PI_HI = F("3.14159"), F("3.14160")
LOG10_LO, LOG10_HI, LOG331_HI = F("2.30258"), F("2.30259"), F("5.803")


def elementary():
    # Machin's identity, pi = 16 atan(1/5) - 4 atan(1/239).
    a, b = atan_bounds(F(1, 5)), atan_bounds(F(1, 239))
    check("Machin pi enclosure", PI_LO < 16*a[0]-4*b[1] <= 16*a[1]-4*b[0] < PI_HI)
    check("log 10", exp_bounds(LOG10_LO)[1] < 10 < exp_bounds(LOG10_HI)[0])
    check("log 331", exp_bounds(LOG331_HI)[0] > 331)
    check("window width", exp_bounds("2.395")[1] < 11 < exp_bounds("2.4")[0])
    check("exp(1/2)", exp_bounds(".5")[1] < F("1.65"))
    c_lo, c_hi = cos_bounds(F(1, 2))
    check("local third derivative and remainder",
          1/c_hi**3 > F("1.479") and 1/c_lo**3 < F("1.480")
          and 1/(6*c_lo**3) < F(".2466") and 4*F(".2466") < F(".99"))
    c_lo, c_hi = cos_bounds(1)
    check("near damping", 1-c_lo < F(".4597")
          and F(".95")*(1-c_hi) > F(".4367"))
    check("nonzero local factors", cos_bounds(F(3, 8))[0] > F(1, 2))


def saddle_and_shape():
    s_min = SCALE_S * isqrt(M_MIN)
    check("saddle trial", F("1.06")/isqrt(M_MIN) < F(".0011")
          and 2*exp_bounds("1.0011")[1]*F("1.0011")**2/F("1.06")**2 < F("4.86"))
    check("reciprocal rounding", SCALE_S < 1/F("1.06") < F(".9434"))
    check("A_1 < m-1", isqrt(M_MIN)+2 < M_MIN and isqrt(M_MIN)**2 == M_MIN)
    check("I window inside the lattice", F("3.4")/22 + F(3, M_MIN) < 1)
    check("I full window", F("4.79")-1/s_min >= F("4.75"))
    # The middle-case count in II retains the unit lost to lattice rounding.
    count2 = F(".2171")
    check("II clipped and full counts", min(F(1, 2), 6-F(12, 11),
          F("4.79")/22-F(1, M_MIN)) > count2)
    check("MY 5.5 rounding failure", NU*F(".217") < V2)
    for label, count, v, w, size in [
            ("I", F("4.75"), V1, W1, s_min),
            ("II", count2, V2, W2, M_MIN)]:
        check(label+" V", NU*count > v)
        check(label+" W incl. finite correction",
              NU*(count**3-count/F(size)**2)/12 > w)
        check(label+" far block length", count*size >= 100)

    ratio = F("1.00107")
    check("A/s", 1+1/s_min < ratio)
    moments = [c*ratio**(k+1) for k, c in enumerate((2, 2, 4, 12))]
    caps = list(map(F, ("2.003", "2.005", "4.014", "12.06")))
    check("I raw moments", all(x < y for x, y in zip(moments, caps)))
    d = F("3.33")
    check("I optimal mean shift", caps[2]/V1 < F("3.327")**2 < d*d)
    check("I W and centered third moment", caps[2] < F("4.02") and
          caps[3]+3*d*caps[2]+3*d*d*caps[1]+d**3*caps[0] < M3)
    check("II universal moment caps", F(6, 4) == F("1.5") and
          F(6**3, 48) == F("4.5") and F(6**4, 16) == 81)
    check("I beta and II beta", 2/(W1*SCALE_S) < F("3.11")
          and 25/(2*W2) < 193000)
    check("tilt upper scale", F("4.5")/2 == F("2.25"))
    # At an actual regime I saddle t = tau(theta) <= 2 exp(theta*A) A^2.
    small = F(1, 180000)
    check("I bridge t < 6s^2", s_min >= 180000 and
          2*exp_bounds(1+small)[1]*(1+small)**2 < 6 and K == 6*(10**7)**2)
    print("MY 5.5: (11/144)*.217 < .01658; count .2171 repairs V and W.")


def arcs():
    s_min = SCALE_S * isqrt(M_MIN)
    a = F("1.00107")
    exp12 = exp_bounds(12)[0]
    check("tail offset includes first lattice step", F(".01")*s_min >= 1)
    check("V tail", 2*a/exp12 < V1/40)
    wt = 2*(F("15.34")**2*a + F("30.68")*a**2 + 2*a**3)/exp12
    check("W tail", wt < F(".00330") < W1/40)
    check("core phases", F("15.33")/WIDTH1 == F(1, 2) and
          (F("2.4")+F("3.33"))/WIDTH1 < F(".187") < F(1, 4) and
          6/WIDTH2 == F(1, 4))
    check("near K curvature", 13*PI_HI**2/27 < F("4.76") < 144)
    reciprocal_squares = sum(F(1, k*k) for k in range(1, 101)) + F(1, 100)
    check("near K curvature via rational integral test",
          F(26, 9)*reciprocal_squares < F("4.76"))
    check("damping interpolation", 2/(W1*s_min) < F(".001") and
          72/(W2*M_MIN) < F(".001") < F(".4367")-F(".4"))
    c = F(".8")
    check("Gaussian third-moment coefficient",
          F(16, 3)**2/(PI_LO*c**5) < CUBIC**2)
    check("Gaussian curvature coefficient", 2*c*c == F("1.28"))
    for label, count, width, far, diagnostic in [
            ("I", F("4.75"), WIDTH1, FAR1, F(".0000346")),
            ("II", F(".217"), WIDTH2, FAR2, FAR2)]:
        mid = NU*F(".49")**3*count**3/(3*PI_HI**2*width**2)
        check(label+" far middle", mid > diagnostic >= far)
        check(label+" far geometric sum", NU*count/2 > far)
        check(label+" far wrapped alpha", NU*count*(1-cos_bounds(F(1, 4))[1]) > far)
    check("normalized torus area", 4*PI_HI**2*F("1.5")*F("4.5") < F("16.33")**2)
    check("global prefactor", 4*(F("2.25")+F(1, M_MIN**2))**2 < F("20.26")
          and F("16.33")*F("20.26") < 331)


def old_ledger():
    """The original box estimates are audited separately at their own threshold."""
    m = 10**30
    s = SCALE_S*isqrt(m)
    L2lo, L2hi = [24+F("13.8")*30*x for x in (LOG10_LO, LOG10_HI)]
    L = sqrt_bounds(L2hi)[1]
    check("MY L and box inclusion", F("31.2")**2 < L2lo < L2hi < F("977.3")
          and L < F("1e-5")*root(isqrt(m))
          and L2hi < min(V1*s/4, W1*s/WIDTH1**2, V2*m/4, W2*m/WIDTH2**2))
    check("MY old local exponent coefficients",
          F(".99")*(1/root(V1)+M3/(W1*root(W1))) < 341 and
          F(".99")*(1/root(V2)+81/(W2*root(W2))) < 153100000)
    check("MY old curvature coefficients", 2/W1 < F("2.94")
          and 72/W2 < 1110000)
    check("MY old regime I conversion to m", 341/root(SCALE_S) < F("351.1")
          and F("2.94")/SCALE_S < F("3.12"))
    check("MY old big-phase tail constants", exp_bounds("3.327")[1] < F("27.9")
          < exp_bounds("3.33")[0] < F("27.94") and
          root(W1)/2 > F(".4129") and 6/root(W1) < F("7.27") and
          root(W2)/2 > F(".004") and F(".004")*isqrt(m) > 6*L)
    # Rtail <= 10^5 m^2 exp(-.4129 sqrt(s_lower)/L), all m >= 10^30.
    check("MY old tail polynomial envelope", F("7.27")*F("1e-5") /
          (SCALE_S*root(SCALE_S)) < 1 and 6*F("27.9")*(5+F("1.5")**2) < 10**5)
    y = root(s)/L
    decay = F(".4129")*y
    check("MY tail upper bound, q condition and monotonicity", y > 900000 and
          65*LOG10_HI-decay < -100000 and decay > 10 and
          F(1, 4)-F("6.9")/L2lo > F(1, 5) and decay/5 > 2)
    check("MY old epsilon budgets", 341*L**3/root(s)+F("2.94")*L2hi/s+F(1,10**8)
          < F(".34") and 153100000*L**3/isqrt(m)+1110000*L2hi/m < F(".005"))
    check("MY old endpoint monotonicity", F("20.7")/L2lo < F(1, 4))
    check("MY old intermediate far constants", FAR1 > F("2.28e-6")
          and FAR2 > F("3.5e-10") and F("2.28e-6")*SCALE_S >= F("2.15e-6")
          and F("3.5e-10")*isqrt(m) >= F("2.15e-6"))
    for label, count, h, size, width, rate in [
            ("I", F("4.75"), F(".5925"), s, WIDTH1, F("2.28e-6")),
            ("II", F(".217"), F(".0271"), F(m), WIDTH2, F("3.5e-10"))]:
        check("MY "+label+" middle subblock and both phase cases",
              count/8-F(9, 8)/size >= h and
              4*NU*h**3/(3*PI_HI**2*width**2) > rate and NU*2*h/4 > rate)
    check("MY large middle phase", F(1, 2) < F(3, 4)**2)  # cos(pi/4) < 3/4
    check("MY near-box power", F(".4367")*F("13.8")-6 == F(".02646")
          and 331/exp_bounds(24*F(".4367"))[0] < F(".0093"))
    check("MY old far endpoint and monotonicity", F("2.15e-6")*isqrt(m) > 2*10**9
          and LOG331_HI+180*LOG10_HI-2*10**9 < -100 and 10**9 > 6)
    check("MY two-sided Gaussian tail at 10^30",
          2/exp_bounds(12)[0] < F("1.24e-5") and L2hi/2 < 500)
    check("MY old sign margin", 1-F("1e-14")-F("1e-211")-F("1.65")*F(".34")
          -F(".0093")-F("1e-6") > F(".42"))
    check("MY phase at old threshold", max(F("3.11")/isqrt(m), F(193000, m))
          < F("1e-14"))
    print("MY box ledger at 10^30: eps_I < .34, eps_II < .005, sign margin > .42.")


def endpoint(label, size, v, w, m3_scaled, curvature, beta_squared, width, far,
             gaussian_exponent, far_exponent, caps, margin):
    """Use S=size, V>=v*S, W>=w*S^3, M3/W^(3/2)<=m3_scaled/sqrt(S).

    curvature and beta_squared are dimensionless upper bounds for H/S^2
    and beta^2/S^2. The far exponent is at least far*S.
    """
    size = F(size)
    phase = beta_squared/(2*w*size)
    third = CUBIC*(1/root(v)+m3_scaled)/(root(size))
    curve = curvature/(F("1.28")*w*size)
    check(label+" table rows", all(value < F(cap) for value, cap in
          zip((phase, third, curve), caps)))
    check(label+" Gaussian exponents", min(v*size/8, w*size/(2*width**2)) >
          gaussian_exponent)
    pref_log = LOG331_HI+84*LOG10_HI
    check(label+" far exponent", pref_log-far*size < -far_exponent)
    # All Gaussian exponents exceed 100; all far exponents exceed or equal 15.
    # e > 2 gives a small common dyadic majorant without gigantic powers.
    g = F(2, 2**100)
    far_loss = F(1, 2**100) if far_exponent >= 100 else 1/exp_bounds(15)[0]
    check(label+" residual tail conversion", gaussian_exponent >= 100
          and far_exponent >= 15 and exp_bounds(1)[0] > 2)
    bound = 1 - phase - third - curve - g - far_loss
    check(label+" final margin", bound > F(margin))
    row = [outward(x, 9, True) for x in (phase, third, curve)]
    print(f"{label}: phase <= {row[0]}, cubic <= {row[1]}, curvature <= {row[2]},"
          f" G < 2 exp(-{gaussian_exponent}), far < exp(-{far_exponent}),"
          f" B > {outward(bound, 6, False)}")


def main():
    elementary()
    saddle_and_shape()
    arcs()
    old_ledger()
    s = SCALE_S*isqrt(M_MAIN)
    t1 = M3/(W1*root(W1))
    t2 = 6/root(W2)  # M3 <= 6m W, using the same W on both sides.
    check("large m far envelopes decrease", FAR1*s/2 > 6 and FAR2*M_MAIN > 6)
    endpoint("m>=10^14 I", s, V1, W1, t1, 4, 4, WIDTH1, FAR1, 3400, 126,
             ("3.12e-7", ".590", "4.87e-7"), ".409")
    endpoint("m>=10^14 II", M_MAIN, V2, W2, t2, 144, 25, WIDTH2, FAR2, 10**6, 10**5,
             ("2e-9", ".000396", "1.74e-8"), ".999")

    b = isqrt(K-1)+1
    h = (M_MIN-7)//(4*b)
    check("band left endpoint", (b-1)**2 < K <= b*b and b == 24494898 and h == 408
          and 3**h > 4*K*(K+1)**4)
    check("band-to-saddle handoff", M_MIN >= 9 and 5*M_MAIN < K and
          2*K < 5*M_MIN**2-5*M_MIN+4)
    check("finite interval prefactor", LOG331_HI+84*LOG10_HI < F("199.221") < 200)
    print(f"Band K={K}: ceil(sqrt(K))={b}, h={h}, exact integer comparison passed.")
    endpoint("4e10..1e14, t>K, I", 10**7, V1, W1, t1, 4, 4, WIDTH1, FAR1, 3600, 145,
             ("3e-7", ".573", "4.6e-7"), ".427")
    endpoint("4e10..1e14, t>K, II", M_MIN, V2, W2, t2, 144, 25, WIDTH2, FAR2, 2200, 15,
             ("4.81e-6", ".01978", "4.33e-5"), ".9801")
    check("center gap reached before 1/(6m)", W2*M_MIN/6 > F(5, 2))
    print("PASS: the analytic bound and the combined m >= 40000000000 threshold.")


if __name__ == "__main__":
    main()
