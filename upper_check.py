"""Deterministic finite checks of upper.tex. Standard library, Python 3.10+.

All Pauli phases are integer exponents of i. No floating point is used.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import permutations
import json
from math import comb, factorial
from pathlib import Path


def check(ok, what):
    if not ok:
        raise ArithmeticError(what)


# I,X,Y,Z coded 0,1,2,3. XY=iZ, YZ=iX, ZX=iY.
PHASE = ((0, 0, 0, 0), (0, 0, 1, 3), (0, 3, 0, 1), (0, 1, 3, 0))
WORDS = ("ABRS", "ABSR", "ARBS", "ASBR", "ARSB", "ASRB")  # S is R'
RATES = (F(1, 4), F(1, 2), F(9, 10))


def phase(a, b):
    e = 0
    while a and b:
        e += PHASE[a & 3][b & 3]
        a >>= 2
        b >>= 2
    return e % 4


def word_phase(labels):
    u = e = 0
    for v in labels:
        e += phase(u, v)
        u ^= v
    check(u == 0, "word must be scalar")
    return e % 4


def symplectic(a, b, mask):
    # A one-site pair of binary digits has form a0*b1 + a1*b0.
    return ((((a >> 1) & b) ^ ((b >> 1) & a)) & mask).bit_count() % 2


def weight(a):
    w = 0
    while a:
        w += bool(a & 3)
        a >>= 2
    return w


def equal_weight_count(k, w):
    # For equal weight, the three two-active site types have equal
    # counts j, the all-active type has count w-2j.
    return sum(factorial(k) * 3**(3*j) * 6**(w-2*j)
               // (factorial(j)**3 * factorial(w-2*j) * factorial(k-w-j))
               for j in range(min(w//2, k-w) + 1))


def shells():
    dp = Counter({(0, 0, 0): 1})
    types = {(0, 0, 0): 1, (0, 1, 1): 3, (1, 0, 1): 3,
             (1, 1, 0): 3, (1, 1, 1): 6}
    rows = []
    for k in range(1, 17):
        nxt = Counter()
        for (i, j, l), count in dp.items():
            for (x, y, z), mul in types.items():
                nxt[i+x, j+y, l+z] += count * mul
        dp = nxt
        check(sum(dp.values()) == 16**k, "full mass")
        diag = [dp[w, w, w] for w in range(k+1)]
        check(diag == [equal_weight_count(k, w) for w in range(k+1)], "shell count")
        for w in range(k+1):
            check(diag[w] % (comb(k, w) * 3**w) == 0, "integral regular degree")
        row = dict(k=k, shell_count_including_imaginary=diag, zero_sum_triples=16**k)
        if k <= 4:
            direct = Counter()
            real = 0
            wt = list(map(weight, range(4**k)))
            for a in range(4**k):
                for b in range(4**k):
                    c = a ^ b
                    m = wt[a], wt[b], wt[c]
                    exponent = word_phase((a, b, c))
                    check(exponent % 2 == sum(m) % 2, "real product parity")
                    direct[m] += 1
                    real += (exponent % 2 == 0 and min(m) > 0)
            check(direct == dp, "all weights by Pauli enumeration")
            check(real == (4**k - 1)*(4**k//2 - 2), "commuting independent pairs")
            row["enumerated_pauli_triples"] = 16**k
            row["real_nonidentity"] = real
        rows.append(row)
    return rows


def haar_three(d, p):
    # Solve the full 6 by 6 permutation Gram system. Compare the
    # three-cycle contribution with a closed form for its coefficient.
    group = list(permutations(range(3)))
    def order(pi):
        return 3 if pi == (0, 1, 2) else 2 if any(i == pi[i] for i in range(3)) else 1
    m2, m3 = (sum(t**j for t in p) for j in (2, 3))
    a = []
    for u in group:
        gram = [F(d ** order(tuple(u.index(i) for i in v))) for v in group]
        a.append(gram + [{3: F(1), 2: m2, 1: m3}[order(u)]])
    for j in range(6):
        check(a[j][j] > 0, "Gram pivot")
        a[j] = [v / a[j][j] for v in a[j]]
        for i in range(6):
            if i != j:
                a[i] = [x - a[i][j] * y for x, y in zip(a[i], a[j])]
    value = d * sum(a[i][-1] for i, u in enumerate(group) if order(u) == 1)
    exact = 2*(d*d*m3 - 3*d*m2 + 2) / ((d*d - 1)*(d*d - 4))
    check(value == exact, "third moment trace coefficient")
    return str(value)


def four_cycles(k, shell=None):
    d = 2**k
    mask = (4**k-1)//3
    wt = list(map(weight, range(4**k)))
    triples = []
    for a in range(1, 4**k):
        for b in range(1, 4**k):
            c = a ^ b
            if not c or (shell is not None and (wt[a], wt[b], wt[c]) != (shell,)*3):
                continue
            e = word_phase((a, b, c))
            if not e % 2:
                triples.append((a, b, c, e, wt[a]+wt[b]+2*wt[c]))
    degree = Counter(a for a, b, c, e, w in triples)
    delta = max(degree.values())
    if shell is not None:
        check(len(triples) == equal_weight_count(k, shell), "full real shell")
        check(len(set(degree.values())) == 1, "regular shell")
    # Signed polynomial coefficients of each weighted cycle sum.
    signed = [Counter() for _ in WORDS]
    negative = [0] * 6
    for a, b, c, e, w in triples:
        for aa, bb, cc, ee, ww in triples:
            x, y, l, m = (symplectic(u, v, mask) for u, v in
                          ((a, aa), (b, bb), (a, bb), (b, aa)))
            predicted = (x+y+l, m, x, y, x+y+m, l)
            # Expand A=PP' and B=QQ' before multiplying. Dropping
            # the product phases here changes the signs.
            blocks = dict(A=(a, aa), B=(b, bb), R=(c,), S=(cc,))
            power = w + ww + wt[a ^ aa] + wt[b ^ bb]
            for index, word in enumerate(WORDS):
                direct = word_phase(v for s in word for v in blocks[s])
                exponent = (direct + e + ee) % 4
                check(exponent == 2 * (predicted[index] % 2), "cycle sign " + word)
                negative[index] += exponent == 2
                signed[index][power] += 1 if exponent == 0 else -1
    tests = []
    for q in RATES:
        square_sum = sum(q**(2*w) for a, b, c, e, w in triples)
        totals = [sum(amount * q**power for power, amount in counts.items())
                  for counts in signed]
        bounds = [square_sum * (d*d if i in (0, 4) else d*delta) for i in range(6)]
        check(all(abs(v) <= cap for v, cap in zip(totals, bounds)), "Hadamard bound")
        tests.append(dict(q=str(q), signed_sums=list(map(str, totals)),
                          upper_bounds=list(map(str, bounds))))
    return dict(k=k, D=d, shell=shell, triples=len(triples), maximum_degree=delta,
                ordered_pairs=len(triples)**2, sign_comparisons=6*len(triples)**2,
                negative_signs=negative, weighted_checks=tests)


def main():
    rows = shells()
    cycles = [four_cycles(2), four_cycles(3, 2)]
    p = (F(1, 2), F(1, 2))
    s = (F(2, 3), F(1, 6), F(1, 6))
    means = [dict(D=d, p=haar_three(d, p), s=haar_three(d, s))
             for d in (4, 8, 16, 256)]
    result = dict(
        status="Post hoc finite algebra checks. No simulation of hardware or asymptotic limits.",
        arithmetic="Integer exponents of i, integer counts, exact rational Gram solve and weights",
        words=list(WORDS), word_notation="A=PP', B=QQ', R=R, S=R'",
        sign_comparisons=sum(row["sign_comparisons"] for row in cycles),
        hadamard_bound_comparisons=6*len(RATES)*len(cycles),
        real_shell_rule="The integer indexed by w counts weights (w,w,w). Keep positive even w for real nonidentity products.",
        shell_checks=sum(row["k"]+1 for row in rows),
        direct_label_triples=sum(row.get("enumerated_pauli_triples", 0) for row in rows),
        mean_description="E[mu_X]/S for p=(1/2,1/2), s=(2/3,1/6,1/6)",
        means=means, signs=cycles, shells=rows)
    Path(__file__).with_name("upper.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: val for key, val in result.items() if key not in ("signs", "shells")},
                     indent=2))


if __name__ == "__main__":
    main()
