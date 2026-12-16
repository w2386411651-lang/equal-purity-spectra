"""Exact certificate for the two-qubit, three-copy discrimination formula.

Standard library only. Matrices use the basis (A1,A2,A3,B1,B2,B3).
No eigenvalue solver, Haar samples, or floating-point comparisons.
"""
from fractions import Fraction as F
from itertools import permutations


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def matrix(n, entry):
    return [[entry(i, j) for j in range(n)] for i in range(n)]


def eye(n):
    return matrix(n, lambda i, j: int(i == j))


def lin(*terms):
    return matrix(len(terms[0][1]),
                  lambda i, j: sum(c * a[i][j] for c, a in terms))


def kron(a, b):
    n = len(b)
    return matrix(len(a) * n, lambda i, j: a[i//n][j//n] * b[i%n][j%n])


def mul(a, b):
    cols = list(zip(*b))
    return [[sum(x*y for x, y in zip(row, col)) for col in cols] for row in a]


def trace(a):
    return sum(row[i] for i, row in enumerate(a))


def perm(p):
    def image(j):
        return sum(((j >> i) & 1) << v for i, v in enumerate(p))
    return matrix(8, lambda i, j: int(i == image(j)))


def channel_degree(a, bits):
    # Twice the sum of the projections onto traceless operators at each bit.
    # Each Pauli word has eigenvalue twice its weight on this set of bits.
    def entry(i, j):
        v = 0
        for b in bits:
            mask = 1 << b
            v += 2*a[i][j]
            if not (i ^ j) & mask:
                v -= a[i & ~mask][j & ~mask] + a[i | mask][j | mask]
        return v
    return matrix(64, entry)


def blocks():
    unit = eye(8)
    trans = [perm(p) for p in permutations(range(3))
             if sum(i == k for i, k in enumerate(p)) == 1]
    c, ci = perm((1, 2, 0)), perm((2, 0, 1))
    centered = [lin((2, x), (-1, unit)) for x in trans]
    a = lin(*[(1, kron(s, t)) for i, s in enumerate(centered)
              for j, t in enumerate(centered) if i != j])
    diff = lin((1, c), (-1, ci))
    b = lin((4, kron(diff, diff)))
    total = lin((1, a), (1, b))
    moment = lin((2, eye(64)), (8, kron(c, c)), (8, kron(ci, ci)),
                 *[(-4, kron(x, x)) for x in trans])
    require(moment == total, "exchange expansion")
    for p in permutations(range(3)):
        op = perm(p)
        fixed = sum(i == j for i, j in enumerate(p))
        expected = 360 if fixed == 0 else 0
        require(trace(mul(total, kron(op, op))) == expected, "Haar moment")
    for bits in (range(3), range(3, 6)):
        for x, degree in [(a, 2), (b, 3)]:
            require(channel_degree(x, bits) == lin((2*degree, x)), "local degree")
    for x in (a, b):
        require(list(map(list, zip(*x))) == x, "symmetric")
    require(mul(a, b) == mul(b, a), "commutator")
    return a, b


def projectors(a, roots):
    # Spectral idempotents multiplied by their integer denominators.
    ans = {}
    for root in roots:
        q, den = eye(64), 1
        for v in roots:
            if v != root:
                q = mul(q, lin((1, a), (-v, eye(64))))
                den *= root - v
        require(mul(q, a) == lin((root, q)), "annihilating polynomial")
        ans[root] = (q, den)
    return ans


def verify():
    a, b = blocks()
    counts = {}
    for x, (p, d) in projectors(a, (-6, 6, 18)).items():
        for y, (q, e) in projectors(b, (-12, 0, 12)).items():
            rank = F(trace(mul(p, q)), d*e)
            if rank:
                counts[x, y] = rank
    require(counts == {(-6, 0): 32, (-6, 12): 4, (6, -12): 8,
                       (6, 0): 16, (18, 12): 4}, "joint ranks")
    # Zeros partition the physical interval. Both sides are affine on each piece.
    knots = {F(0), F(1), F(1, 2)}
    knots.update(F(-x, y) for x, y in counts if y and 0 < F(-x, y) < 1)
    for t in knots:
        norm = sum(n*abs(x+t*y) for (x, y), n in counts.items())
        require(norm == 24*(15+2*t+3*abs(1-2*t)), "trace norm")
    print("Joint ranks (A, B, rank):", sorted((x, y, int(n)) for (x, y), n in counts.items()))
    print("Trace norm verified on [0,1]. Breakpoints:", sorted(map(str, knots)))


def success(p, s, u, v):
    """Use rationals such as F(1, 3) for exact input. Omitted entries are zero."""
    p, s = tuple(map(F, p)), tuple(map(F, s))
    for spectrum in (p, s):
        if not (1 <= len(spectrum) <= 4 and min(spectrum) >= 0 and sum(spectrum) == 1):
            raise ValueError("Expected a normalized two-qubit spectrum.")
    if sum(x*x for x in p) != sum(x*x for x in s):
        raise ValueError("Purities must agree.")
    u, v = F(u), F(v)
    if not (0 <= u <= 1 and 0 <= v <= 1):
        raise ValueError("Retentions must be in [0,1].")
    t = u*v
    delta = abs(sum(x**3 for x in p)-sum(x**3 for x in s))
    return F(1, 2) + delta*t*t*(15+2*t+3*abs(1-2*t))/60


if __name__ == "__main__":
    verify()
    p = (F(1, 2), F(1, 2))
    s = (F(2, 3), F(1, 6), F(1, 6))
    for u, v, answer in [(0, 1, F(1, 2)), (F(1, 2), 1, F(68, 135)),
                         (1, 1, F(14, 27))]:
        require(success(p, s, u, v) == answer, "example")
        print(f"u={u}, v={v}, success={answer}")
    require(success(p, s, F(1, 4), 1) == success(s, p, F(1, 2), F(1, 2)),
            "equal product")
    require(success(p, p, 1, 1) == F(1, 2), "identical hypotheses")
