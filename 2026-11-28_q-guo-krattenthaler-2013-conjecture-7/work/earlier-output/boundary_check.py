"""Integer and rational checks accompanying the Durfee and box-truncation arguments.

Run from the output directory with: py -3 boundary_check.py
"""

from fractions import Fraction as Q
from math import comb, isqrt


def check(condition, label):
    if not condition:
        raise ArithmeticError(label)


def exp_lower(x, terms):
    """Partial Taylor sum, a lower bound for exp(x) at rational x >= 0."""
    term = total = Q(1)
    for j in range(1, terms + 1):
        term *= x / j
        total += term
    return total


def exp_upper(x, terms):
    """Bound all omitted terms by a geometric series."""
    assert 0 <= x < terms + 2
    term = Q(1)
    for j in range(1, terms + 2):
        term *= x / j
    return exp_lower(x, terms) + term / (1 - x / (terms + 2))


def series(m, limit, numerator_factors):
    coeff = [1] + [0] * limit
    for size in [*range(1, m + 1), 2*m - 1, 3*m - 1]:
        for k in range(size, limit + 1):
            coeff[k] += coeff[k-size]
    for size in [1, 1, *numerator_factors]:
        for k in range(limit, size - 1, -1):
            coeff[k] -= coeff[k-size]
    return coeff


def linear_example(m, limit):
    unboxed = series(m, limit, [])
    exact = series(m, limit, range(5*m + 1, 6*m + 1))
    prefix = [0]
    for value in unboxed:
        prefix.append(prefix[-1] + value)
    for k in range(2, limit + 1):
        first_order = (unboxed[k] - prefix[max(0, k-5*m)]
                       + prefix[max(0, k-6*m)])
        if k <= 10*m + 2:
            check(first_order == exact[k], "one-layer identity")
        if first_order < 0:
            return k, first_order, exact[k]
    raise ArithmeticError("Increase limit to locate first negative coefficient")


def verify_hook_band():
    limit = 350**2
    two_colours = [1] + [0] * limit
    loss = [0] * (limit + 1)
    # For each e, two_colours counts pairs of partitions with parts <= e.
    # e=0 contributes zero to the loss throughout the inspected interval.
    for side in range(1, isqrt(limit)//5 + 1):
        for _ in range(2):
            for k in range(side, limit + 1):
                two_colours[k] += two_colours[k-side]
        for k in range(25*side**2, limit + 1):
            loss[k] += 2*two_colours[k-side**2-1]

    smallest_margin = None
    for k in range(2501, limit + 1):
        side = isqrt(4*k)//5
        height = isqrt(81*k)//25
        shift = height*(height+1)
        width_a = 9*side//2
        rank_a = (side*width_a)//2
        width_h = 2*(k-side**2-shift-rank_a)//height
        check(width_h >= 5*height, ("width", k))
        lower_a = comb(side+width_a, side)//(side*width_a+1)
        lower_h = comb(height+width_h, height)//(height*width_h+1)
        margin = lower_a*lower_h-loss[k]
        check(margin > 0, ("hook bound", k, margin))
        if smallest_margin is None or margin < smallest_margin[0]:
            smallest_margin = (margin, k)
    # Exact bounds for the real-variable part in durfee.md, x >= 350.
    check(exp_upper(Q(5, 2), 20) < Q(5**5, 4**4), "5-to-1 entropy")
    check(exp_upper(Q(27, 10), 22) < Q(6**6, 5**5), "6-to-1 entropy")
    check(exp_upper(Q(26, 5), 30) < 200, "rounding loss")
    check(exp_lower(Q(2527, 1000), 16) > Q(25, 2), "log 12.5")
    check(exp_lower(Q(152, 1000)*350, 80) > 1584*350**7,
          "dominance from x=350")
    check(smallest_margin[0] > 64, "extra margin for linear band")
    print("Hook band PASS; degrees checked:", limit - 2500,
          "smallest integer surplus and degree:", *smallest_margin)


def verify_small_linear_band():
    limit = 11*1099
    rectangle = [1] + [0]*limit
    equality = []
    tested = 0
    for m in range(1, 1100):
        # Ratio of the factorial products for rectangles at m and m-1.
        for step in range(6*m - 5, 6*m + 1):
            for k in range(limit, step-1, -1):
                rectangle[k] -= rectangle[k-step]
        for step in [m, *range(5*m - 4, 5*m + 1)]:
            for k in range(step, limit+1):
                rectangle[k] += rectangle[k-step]
        if m < 5:
            continue
        coeff = rectangle[:11*m+1]
        for k in range(11*m, 1, -1):
            coeff[k] += coeff[k-2]-2*coeff[k-1]
        coeff[1] -= 2*coeff[0]
        for step in (2*m-1, 3*m-1):
            for k in range(step, 11*m+1):
                coeff[k] += coeff[k-step]
        for k in range(5*m+1,11*m+1):
            check(coeff[k] >= 9, ("linear band", m, k, coeff[k]))
            if coeff[k] == 9:
                equality.append((m,k))
        tested += 6*m
    check(equality == [(5,27),(5,29)], "linear equality cases")
    print("Linear band PASS; coefficients checked:", tested, "equality:", equality)


def main():
    # 0.7 log 4 > .97. For x>250, floor(x/sqrt(2)) >= .70x.
    check(exp_upper(Q(97, 70), 20) < 4, "positive witness entropy")
    check((Q(7, 10) + Q(1, 250))**2 < Q(1, 2), "witness floor")
    # (2/50) log(5 e^2 50^4/4) < .72 reduces to 5*50^4/4 < e^16.
    check(exp_lower(Q(16), 35) > Q(5 * 50**4, 4), "small Durfee sizes")
    check(exp_lower(Q(125, 2), 20) > 8*250**4, "dominance at x=250")
    m, k, d = 20000, 160000, 282
    check(d == isqrt(k//2), "Durfee witness side")
    witness = comb(2*d, d)//(d*d + 1)
    loss = 2*sum(comb(m, j)*comb(5*m, j) for j in range(16))
    check(witness > loss, "exact Durfee witness at quadratic endpoint")
    print("Durfee constants PASS; witness/loss decimal digits:",
          len(str(witness)), len(str(loss)))
    results = {m: linear_example(m, limit)
               for m, limit in [(5, 100), (10, 240), (15, 400)]}
    check([v[:2] for v in results.values()]
          == [(67, -3), (200, -26826), (385, -365840872)], "first-order examples")
    for m, result in results.items():
        print("m, first negative degree, truncated coefficient, actual coefficient:",
              m, *result)
    verify_hook_band()
    verify_small_linear_band()


if __name__ == "__main__":
    main()
