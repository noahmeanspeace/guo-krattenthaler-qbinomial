"""Independent certificate for c_m(k) >= 9 on 5m < k <= 11m, m >= 5.

Run: py -3 outputs/review_linear_check.py
Uses only the Python standard library. No input files or floating point.
"""

from fractions import Fraction as Q
from itertools import accumulate

K = 524288
M = 1323


def require(ok, label):
    if not ok:
        raise ArithmeticError(label)


def constants():
    """Rational proofs of the decimal comparisons in the infinite tail."""
    require(sum(Q(1, j*j) for j in range(1, 11)) + Q(1, 10) < Q("1.65"),
            "upper bound on reciprocal squares")
    require(4*Q("1.65")*10/11 < Q("2.45")**2, "rectangle loss exponent")
    # log(2) = 2 atanh(1/3); bound the tail starting at power 9.
    x = Q(1, 3)
    partial = 2*sum(x**j/j for j in (1, 3, 5, 7))
    require(Q(".693") < partial and
            partial+2*x**9/(9*(1-x*x)) < Q(".69315"), "log(2) bounds")
    require((Q(181, 50)*Q(".693"))**2*(K-10) > Q("2.508")**2*K,
            "scale-up exponent, least t")
    require(Q(".058")**2*K > Q("41.99")**2, "left side at K")
    # K=2^19 gives log(8*(K+1)^3) = 60 log(2) + 3 log(1+1/K).
    require(K == 2**19 and 60*Q(".69315")+Q(3, K) < Q("41.60"),
            "right side at K")
    require(Q(".029")**2*K > 9, "positive derivative for every t >= K")
    print("Infinite-tail constants passed.", flush=True)


def ordinary_partitions():
    """Invert Euler's product; construct its two sparse sign lists separately."""
    p = [0]*K
    p[0] = 1
    plus, minus = [], []
    j = 1
    while j*(3*j-1)//2 < K:
        shifts = plus if j % 2 else minus
        shifts.extend((j*(3*j-1)//2, j*(3*j+1)//2))
        j += 1
    pos = neg = 0
    for n in range(1, K):
        while pos < len(plus) and plus[pos] <= n:
            pos += 1
        while neg < len(minus) and minus[neg] <= n:
            neg += 1
        p[n] = (sum(p[n-i] for i in plus[:pos])
                - sum(p[n-i] for i in minus[:neg]))
    # Independent check of the normalization, signs, and indexing at small n.
    coins = [1]+[0]*256
    for part in range(1, len(coins)):
        for n in range(part, len(coins)):
            coins[n] += coins[n-part]
    require(p[:len(coins)] == coins, "partition coin-product calibration")
    return p


def partition_bounds():
    p = ordinary_partitions()
    bit_gap = None
    for u in range(2**16, 2**18):
        require(p[u] > 0, "nonpositive partition count")
        b = p[u].bit_length()-1
        gap = (50*b)**2-181**2*(u+1)
        if bit_gap is None or gap < bit_gap[0]:
            bit_gap = (gap, u, b)
    require(bit_gap[0] >= 0, "bit-length inequality")
    # Padded prefix: pref[n] sums p(0),...,p(n-1). This absorbs the -1 in S.
    pref = list(accumulate(p, initial=0))
    weakest = None
    for t in range(M+1, K):
        m = max(M, 1+(t-1)//11)
        bound = (p[t]+p[t-2]-2*p[t-1]
                 -2*(pref[t-m]+pref[max(0, t-5*m)]))
        if weakest is None or bound < weakest[0]:
            weakest = (bound, t, m)
    require(weakest[0] >= 64, "finite rectangle-loss bound")
    print("Bit table: count, minimum squared slack, u, floor(log2 p(u)):",
          2**18-2**16, *bit_gap, flush=True)
    print("Difference table: count, minimum lower bound, t, m0:",
          K-M-1, *weakest, flush=True)


def divide_geometric(values, step):
    for k in range(step, len(values)):
        values[k] += values[k-step]


def small_rectangles():
    """Compute A_m directly, then include all contributing numerator layers."""
    base = [1]+[0]*(11*(M-1))
    best = None
    ties = []
    checked = 0
    for m in range(2, M):
        divide_geometric(base, m)
        if m < 5:
            continue
        a = base[:11*m+1]
        divide_geometric(a, 2*m-1)
        divide_geometric(a, 3*m-1)
        # Through degree 11m the distinct pair i<j is unrestricted by j<=m.
        # The pair contribution uses [q^v] A_m/(1-q^2), v=k-10m-3.
        pair = a[:m-2]
        divide_geometric(pair, 2)
        for k in range(5*m+1, 11*m+1):
            coefficient = a[k]-a[k-1]-a[k-5*m-1]
            if k >= 6*m+1:
                coefficient += a[k-6*m-1]
            if k >= 10*m+3:
                coefficient += pair[k-10*m-3]
            checked += 1
            if best is None or coefficient < best:
                best = coefficient
                ties = []
            if coefficient == best:
                ties.append((m, k))
    require(checked == 6*sum(range(5, M)), "count of degree-parameter pairs")
    require(best == 9 and ties == [(5, 27), (5, 29)], "minimum and equality set")
    print("Direct numerator expansion: count, minimum, ties:", checked, best, ties,
          flush=True)


if __name__ == "__main__":
    constants()
    small_rectangles()
    partition_bounds()
    print("PASS")
