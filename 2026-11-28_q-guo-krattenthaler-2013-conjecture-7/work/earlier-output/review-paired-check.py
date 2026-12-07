"""Exact rational certificates for the paired Route C audit (Python 3)."""
from fractions import Fraction as F
from math import factorial


def exp_minus_upper(x):
    """exp(-x) <= reciprocal of a positive Taylor partial sum for exp(x)."""
    assert x >= 0
    x = min(x, F(160))
    term = total = F(1)
    for j in range(1, 221):
        term *= x / j
        total += term
    return 1 / total


def cos_bound(x, last):
    # Last even index gives an upper bound, last odd gives a lower bound.
    assert 0 <= x <= F("2.05") and last >= 2
    return sum((-1)**j * x**(2*j) / factorial(2*j)
               for j in range(last + 1))


def certify_near(c, w, s4, h, beta, claimed):
    rest = claimed - ((3/c**3 + F(1, 4))*s4 + h/(2*c*c*w))
    assert rest > 0 and rest**2 > beta**2*s4/(2*w)


m = F(830000)
s = m / F("122.48")
a_ratio = F("1.00107")  # A/s <= 1+1/s (even 1.001 suffices).
assert F("122.48")**2 > 15000 and s > 1000
# Upper bound for exp(1.001) by the series and a geometric tail.
y = F("1.001")
exp_y = sum(y**j/factorial(j) for j in range(13))
exp_y += y**13/factorial(13)/(1-y/14)
assert 2*exp_y*1001**2 < 5500000 < m*m/2500
assert 2*exp_y*y**2 < 6
nu = F(11, 144)
for q, length, v, w in [(s, F("4.75"), F(".3628"), F(".682")),
                        (m, F(".5"), F(".038"), F(".00079"))]:
    assert nu*length >= v and nu*length*(length**2-1/q**2)/12 > w

v1, w1, v2, w2 = map(F, (".3628", ".682", ".038", ".00079"))
S2, S3 = F("4.014"), F("12.06")
assert 4*a_ratio**3 < S2 and 12*a_ratio**4 < S3
assert S2/v1 < F("3.33")**2
m4 = 48*a_ratio**5 + 4*F("3.33")*S3 + 3*S2**2/v1
assert 3/v1 + m4/w1**2 < F("743.834") < 744
assert 3/v2 + 36/w2 < F("45648.568") < 45649
certify_near(F(".70"), w1, 744, F(4), F(2), F("6745.984"))
certify_near(F(".68"), w2, 45649, F("3.47"), F("2.5"), F("465137.322"))
assert 13/(4*cos_bound(F(".25"), 5)**2) < F("3.47")

tail = 2*exp_minus_upper(F(12))
btrim = F("15.34")
assert tail*a_ratio < v1/40
assert tail*(btrim**2*a_ratio+2*btrim*a_ratio**2+2*a_ratio**3) < w1/40
for angle, mass, lower, half_log, c in [
        (F(".7")+F("15.33")/14, F(".95"), F(".3603"), 2/(w1*s), F(".70")),
        (F("2.05"), F(1), F(".3476"), F("3.47")/(2*w2*m), F(".68"))]:
    assert mass*(1-cos_bound(angle, 6))/angle**2 > lower
    assert lower-half_log > c/2

pi_upper = F(355, 113)
assert 4*pi_upper**2*F("2.003")*F("4.02") < F("17.84")**2
assert 4*pi_upper**2*F("1.5")*F("4.5") < F("16.33")**2
assert 4*F("16.33")*(F("2.25")+1/m**2)**2 < 331
assert 1+(a_ratio/4)**2 < F("1.064")
assert 1/(cos_bound(F(".6"), 5)*cos_bound(F(".9"), 5)) < F("1.96")


def certify_far(x, length, u, block_k, block_b, kh, h0, gap,
                low, high, normal, kernel, low_pref, mid_pref):
    k = nu*(F(1, 2)-u*u/24)*length*(length**2-1/x**2)/12
    assert k > block_k and nu*length*cos_bound(u, 5) > block_b
    assert nu*length*(1-cos_bound(gap, 6)) > low
    assert min(block_k*h0*h0, nu*length/2) >= high
    assert kernel*normal*kh/3 < low_pref   # pi > 3
    assert (kernel*normal)**2 < 32*block_b*block_k*mid_pref**2


certify_far(s, F("4.749"), F(".60"), F(".330"), F(".299"), F(1,14), F(1,4),
            F(".7")-F("5.73")/14, F(".0152"), F(".0206"), F("17.84"),
            F("1.064"), 1, 11)
certify_far(m, F(".49999"), F(".25"), F(".0003957"), F(".037"), F(1,6),
            F(".6"), F(".05"), F(".0000477"), F(".0001422"), F("16.33"),
            F("1.96"), 2, 1500)
assert F(".330")/196 > F(".00168") and F(".0003957")/36 > F(".00001099")


def sign(x, phase, near, e1, e2, pref, low, midpref, mid, high, margin):
    errors = [phase/x, near/x, exp_minus_upper(e1*x)+exp_minus_upper(e2*x),
              pref*x*exp_minus_upper(low*x), midpref*exp_minus_upper(mid*x),
              331*m**6*exp_minus_upper(high*x)]
    assert low*x > 1 and high*x > 6
    assert sum(errors) < 1-margin


sign(s, 2/w1, F(6750), v1*F(".7")**2/2, w1/392, 1, F(".0152"),
     11, F(".00168"), F(".0206"), F(".003362337"))
sign(m, F("6.25")/(2*w2), F(466000), v2*F("1.05")**2/2, w2/72, 2,
     F(".0000477"), 1500, F(".00001099"), F(".0001422"), F(".269774280"))
print("Passed exact moment, pairing, minor-arc and endpoint certificates.")
