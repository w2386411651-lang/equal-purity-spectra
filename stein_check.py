"""Finite checks of the Haar transfer identity in strong.tex. Python 3.10+.

All Gram projections and comparisons use rational arithmetic. The test is
post hoc and checks small instances of identities, not asymptotic bounds.
Run this file to regenerate stein.json in the same directory.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import permutations, product
from math import isqrt, lcm, factorial
from pathlib import Path
import json


def check(condition, message):
    if not condition:
        raise ArithmeticError(message)


def cycles(perm):
    out, seen = [], set()
    for a in range(len(perm)):
        if a in seen:
            continue
        block = []
        while a not in seen:
            seen.add(a)
            block.append(a)
            a = perm[a]
        out.append(tuple(block))
    return tuple(out)


@lru_cache(None)
def group(l):
    perms = tuple(permutations(range(l)))
    idx = {p: j for j, p in enumerate(perms)}
    decomps = tuple(cycles(p) for p in perms)
    counts = tuple(map(len, decomps))
    # The exponent of D in the ordinary permutation trace Gram matrix.
    gram = []
    for p in perms:
        inv = tuple(p.index(i) for i in range(l))
        gram.append(bytes(counts[idx[tuple(inv[j] for j in r)]] for r in perms))
    return perms, decomps, tuple(gram)


def solve(a, b):
    aug = [list(map(F, row)) + [F(rhs)] for row, rhs in zip(a, b)]
    for i in range(len(b)):
        check(aug[i][i] != 0, "Gram pivot")
        pivot = aug[i][i]
        aug[i] = [v/pivot for v in aug[i]]
        for j in range(len(b)):
            if i != j:
                x = aug[j][i]
                aug[j] = [u-x*v for u, v in zip(aug[j], aug[i])]
    return tuple(row[-1] for row in aug)


def profile(blocks, powers):
    # Conjugation preserving the colors (input powers). The final solution
    # is checked against every row of the full, uncompressed Gram system.
    keys = []
    for block in blocks:
        colors = tuple(powers[j] for j in block)
        keys.append(min(colors[j:] + colors[:j] for j in range(len(colors))))
    return tuple(sorted(keys))


def moment(theta, l):
    return sum(a**l for a in theta)


@lru_cache(None)
def projection(d, theta, powers):
    l = len(powers)
    check(d >= l, "D must be at least the tensor order")
    perms, decomps, gram = group(l)
    dp = [d**i for i in range(l+1)]
    classes = {}
    rhs = []
    for i, blocks in enumerate(decomps):
        classes.setdefault(profile(blocks, powers), []).append(i)
        v = F(1)
        for block in blocks:
            v *= moment(theta, sum(powers[j] for j in block))
        rhs.append(v)
    index_sets = list(classes.values())
    reps = [s[0] for s in index_sets]
    reduced = [[sum(dp[gram[i][j]] for j in s) for s in index_sets] for i in reps]
    sol = solve(reduced, [rhs[i] for i in reps])
    den = lcm(*(x.denominator for x in sol), *(x.denominator for x in rhs))
    num = [0]*len(perms)
    for block, x in zip(index_sets, sol):
        for j in block:
            num[j] = int(den*x)
    for i, row in enumerate(gram):
        check(sum(dp[t]*x for t, x in zip(row, num)) == den*rhs[i],
              "uncompressed Gram residual")
    return tuple(num), den


# Explicit multiplication table used only for output trace contractions.
# Labels are the first two qubits, padded with identities on later qubits.
chars = 'IXYZ'
mult = {}
for a in chars:
    mult[a, a] = ('I', 0)
    mult['I', a] = mult[a, 'I'] = (a, 0)
for a, b, c in ('XYZ', 'YZX', 'ZXY'):
    mult[a, b], mult[b, a] = (c, 1), (c, 3)


@lru_cache(None)
def word_trace(word):
    phase = 0
    for site in (0, 1):
        digit = 'I'
        for label in word:
            digit, angle = mult[digit, label[site]]
            phase = (phase+angle) % 4
        if digit != 'I':
            return None
    return phase


def label_phase(a, b):
    # Compute Pauli action on |00> with X/Z bits, independently of mult.
    def bits(key):
        return tuple(int(x in 'XY') for x in key), tuple(int(x in 'ZY') for x in key)
    xa, za = bits(a)
    xb, zb = bits(b)
    out = ''.join(('I', 'Z', 'X', 'Y')[2*(u^v)+(s^t)]
                  for u,v,s,t in zip(xa,xb,za,zb))
    angle = (a.count('Y') + b.count('Y') - out.count('Y')
             + 2*sum(s*v for s,v in zip(za,xb))) % 4
    return out, (1, 0, -1, 0)[angle], angle


@lru_cache(None)
def contraction_patterns(l, paired):
    # P_pi |v_1,...> = |v_pi(1),...>. Moving it past the outer trace
    # gives cycles of pi composed with the optional final transposition.
    perms, decomps, _ = group(l)
    if not paired:
        return decomps
    return tuple(cycles((p[1],p[0])+p[2:]) for p in perms)


def run_case(d, theta):
    root = isqrt(d)
    check(root**2 == d, "choose square dimensions for rational x and z")
    m2 = moment(theta, 2)

    @lru_cache(None)
    def raw(labels, powers, paired=False):
        if not labels:
            return F(1)
        nums, den = projection(d, theta, powers)
        total = [0,0,0,0]
        for num, blocks in zip(nums, contraction_patterns(len(labels), paired)):
            angle = 0
            for block in blocks:
                phase = word_trace(tuple(labels[j] for j in block))
                if phase is None:
                    break
                angle += phase
            else:
                total[angle % 4] += num*d**len(blocks)
        check(total[1] == total[3], "imaginary residual")
        return F(total[0]-total[2], den)

    def xs(labels):
        return root**len(labels)*raw(tuple(sorted(labels)), (1,)*len(labels))

    def gamma(a, s, rest):
        # E[Gamma(x_a,x_s) product_{j in rest} x_j].
        label, sign, _ = label_phase(a,s)
        rest = tuple(sorted(rest))
        units = (1,)*len(rest)
        leading = sign*raw((label,)+rest, (2,)+units)
        crossed = raw((a,s)+rest, (1,1)+units, True)
        return root**len(rest)*(leading-crossed)

    tests = []
    def transfer(a, A, h, tag):
        # Check m2 E[A partial_a h] and every right-hand component
        # separately, including the subtraction of the identity label.
        lhs = sum((m2*xs(A+h[:i]+h[i+1:]) for i,s in enumerate(h) if s == a),F(0))
        principal = xs((a,)+A+h)
        product_rule = sum((gamma(a,s,A[:i]+A[i+1:]+h)
                            for i,s in enumerate(A)),F(0))
        correction = F(0)
        for i,s in enumerate(h):
            rest = A+h[:i]+h[i+1:]
            correction += gamma(a,s,rest) - int(s==a)*m2*xs(rest)
        check(lhs == principal-product_rule-correction, "Stein transfer "+tag)
        tests.append(dict(test=tag, derivative=a, A=list(A), h=list(h),
                          lhs=str(lhs), principal=str(principal),
                          gamma_product_rule=str(product_rule),
                          delta_correction=str(correction)))

    for (a,b,c),tag in [(('XI','IX','XX'),'commuting_positive'),
                        (('XX','YY','ZZ'),'commuting_negative'),
                        (('XI','YI','ZI'),'anticommuting')]:
        # For f=x_a x_b x_c, transfer the next derivative in each row.
        transfer(a, (), (a,), tag+'_1')
        transfer(b, (a,), (a,b), tag+'_2')
        transfer(c, (a,b), (a,b,c), tag+'_3')
        transfer(c, (a,b), (c,c), tag+'_repeated')
    transfer('XX', ('XX','XI'), ('XI',), 'diagonal_product_rule')
    transfer('XI', ('YI',), ('XI','XI','YI'), 'imaginary_phase')
    mixed = []
    for u,v in ((1,1),(1,2),(2,2)):
        for a,b in (('XI','XI'),('XI','IX'),('XX','YY'),('XI','YI')):
            actual = d*raw((a,b),(u,v))
            expected = int(a==b)*d*(d*moment(theta,u+v)
                        -moment(theta,u)*moment(theta,v))/(d*d-1)
            check(actual == expected, "two-label mixed moment")
            mixed.append(dict(u=u,v=v,a=a,b=b,value=str(actual)))
    check(any(F(t['gamma_product_rule']) for t in tests), "vacuous product rule")
    check(any(F(t['delta_correction']) for t in tests), "vacuous correction")
    return dict(D=d, spectrum=list(map(str,theta)), m2=str(m2), transfers=tests,
                mixed_moments=mixed, all_residuals_zero=True)


def main():
    labels = [''.join(row) for row in product(chars,repeat=2)]
    phases = [0]*4
    for a,b in product(labels,repeat=2):
        c, _, angle = label_phase(a,b)
        check(word_trace((a,b,c)) == angle, "phase cross check")
        phases[angle] += 1
    spectra = [(F(1,2),F(1,2)),(F(2,3),F(1,6),F(1,6)),(F(1,2),F(1,3),F(1,6))]
    cases = [run_case(d,p) for d in (16,64,256) for p in spectra]
    report = dict(scope="Post hoc finite identity checks only. No asymptotic estimate is certified.",
                  method="Exact rational Haar projection. Every uncompressed Gram row verified.",
                  tensor_orders=list(range(1,7)),largest_gram_order=factorial(6),
                  coordinates="x_a=sqrt(D) Tr(X P_a), z_a=sqrt(D) Tr(X^2 P_a); nonidentity labels",
                  convention="lhs = principal - gamma_product_rule - delta_correction",
                  labels="First two qubits shown, identities on all later qubits",
                  phases_1_i_minus1_minusi=phases,
                  transfer_checks=sum(len(t['transfers']) for t in cases),
                  mixed_checks=sum(len(t['mixed_moments']) for t in cases),
                  all_exact_residuals_zero=True,cases=cases)
    target = Path(__file__).with_name('stein.json')
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('Verified',report['transfer_checks'],'transfer identities,',
          report['mixed_checks'],'mixed moments,',sum(phases),'phases.')


if __name__ == '__main__':
    main()
