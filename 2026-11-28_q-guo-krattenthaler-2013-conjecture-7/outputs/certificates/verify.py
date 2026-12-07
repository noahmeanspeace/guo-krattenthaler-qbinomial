"""Exact baseline for Guo--Krattenthaler, Conjecture 7.4 (arXiv:1301.7651).

From the project directory: py -3 outputs/verify.py
The default run writes baseline.jsonl beside this script. Python 3.9+,
standard library only. Coefficients are in ascending exponent order.
"""
import argparse
import hashlib
import json
from math import comb
from pathlib import Path
import tempfile


def require(ok, message):
    if not ok:
        raise ArithmeticError(message)


def grow_rectangle(old, side, other):
    """Increase one side to 'side', keeping the perpendicular side 'other'.

    The new Gaussian polynomial is old*(1-q^(side+other))/(1-q^side).
    Compute through its full degree, with independently computed upper half.
    """
    if other == 0:
        return old
    top = side + other
    size = side * other + 1
    new = old + [0] * other
    for i in range(top, size):
        new[i] -= old[i - top]
    for i in range(side, size):
        new[i] += new[i - side]
    return new


def pascal(rows, k):
    """Independent Gaussian recurrence G(r,j)=G(r-1,j)+q^(r-j)G(r-1,j-1)."""
    table = [[1]] + [[] for _ in range(k)]
    for r in range(1, rows + 1):
        for j in range(min(r, k), 0, -1):
            shift = r - j
            previous = table[j - 1]
            poly = table[j]
            poly.extend([0] * (len(previous) + shift - len(poly)))
            for i, value in enumerate(previous, shift):
                poly[i] += value
    return table[k]


def long_divide_qinteger(poly, length):
    """Monic long division by 1+q+...+q^(length-1), highest degree first."""
    rem = poly.copy()
    quotient = [0] * (len(poly) - length + 1)
    for i in reversed(range(len(quotient))):
        lead = rem[i + length - 1]
        quotient[i] = lead
        for j in range(i, i + length):
            rem[j] -= lead
    require(not any(rem), "q-Pascal reference has nonzero remainder")
    return quotient


def check(n, gaussian, calibrate):
    a, b = 10 * n - 1, 15 * n - 1
    degree = 125 * n * n - 25 * n + 4
    total = comb(30 * n, 5 * n)
    require(len(gaussian) == 125 * n * n + 1 and sum(gaussian) == total,
            f"n={n}: Gaussian degree or value at 1")
    # (1-q)^2 G, including both coefficients above deg(G).
    numerator = gaussian + [0, 0]
    for i in range(len(numerator) - 1, 1, -1):
        numerator[i] += numerator[i - 2] - 2 * numerator[i - 1]
    numerator[1] -= 2 * numerator[0]
    series = numerator.copy()
    for step in (a, b):
        for i in range(step, len(series)):
            series[i] += series[i - step]
    # A run of a+b zeros covers the complete possible numerator residual.
    # Above this point the homogeneous recurrence extends the zeros forever.
    tail = series[degree + 1:]
    require(len(tail) == a + b and not any(tail), f"n={n}: denominator tail")
    p = series[:degree + 1]
    require(p[0] == p[-1] == 1, f"n={n}: endpoint or degree")
    require(p == p[::-1], f"n={n}: reciprocity")
    require(sum(p) * a * b == total, f"n={n}: quotient at 1")
    negatives = [[i, c] for i, c in enumerate(p) if c < 0]
    require(negatives == [[1, -1], [degree - 1, -1]], f"n={n}: {negatives}")
    if calibrate:
        reference = pascal(30 * n, 5 * n)
        require(reference == gaussian, f"n={n}: q-Pascal Gaussian mismatch")
        quotient = long_divide_qinteger(long_divide_qinteger(reference, b), a)
        require(quotient == p, f"n={n}: q-Pascal quotient mismatch")
    # Hash signed, fixed-width little-endian integers, with no separators.
    width = (max(p).bit_length() + 1 + 7) // 8
    digest = hashlib.sha256()
    for start in range(0, len(p), 4096):
        digest.update(b"".join(c.to_bytes(width, "little", signed=True)
                               for c in p[start:start + 4096]))
    zeros = p.count(0)
    return dict(n=n, degree=degree, coefficients=len(p), endpoints=[p[0], p[-1]],
                symmetric=True, denominator_tail_length=len(tail),
                denominator_tail_nonzero=0, negatives=negatives, zero_count=zeros,
                positive_count=len(p)-zeros-len(negatives), q_at_1=sum(p),
                q_pascal_checked=calibrate, signed_le_bytes_per_coefficient=width,
                coefficients_sha256=digest.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-n", type=int, default=60)
    parser.add_argument("--pascal-through", type=int, default=4)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().with_name("baseline.jsonl"))
    args = parser.parse_args()
    if args.max_n < 1 or args.pascal_through < 0:
        parser.error("require max-n >= 1 and pascal-through >= 0")
    gaussian = [1]
    height = width = 0
    # Publish only after all requested cases succeed.
    with tempfile.NamedTemporaryFile(mode="w", encoding="ascii", newline="\n",
                                     dir=args.output.parent, delete=False) as log:
        temporary = Path(log.name)
    try:
        with temporary.open("w", encoding="ascii", newline="\n") as log:
            for n in range(1, args.max_n + 1):
                while width < 25 * n:
                    width += 1
                    gaussian = grow_rectangle(gaussian, width, height)
                while height < 5 * n:
                    height += 1
                    gaussian = grow_rectangle(gaussian, height, width)
                row = check(n, gaussian, n <= args.pascal_through)
                log.write(json.dumps(row, separators=(",", ":")) + "\n")
                log.flush()
                print(f"n={n} degree={row['degree']} OK", flush=True)
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
