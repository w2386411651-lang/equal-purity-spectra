"""Exact finite identities for two integrations by parts in lower.tex.

Run with Python 3.10+. Only the standard library is used. The finite
calculations do not certify an asymptotic result. A coefficient is a pair
of rational real and imaginary parts. A monomial is a sorted tuple of
(Pauli word, bra column, ket column) factors F_ij(P)=<u_i|P|u_j>.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import permutations, product
from math import isqrt
from pathlib import Path
import json

ZERO = (F(0), F(0))
ONE = (F(1), F(0))
RANK = 3


def check(p, why):
    if not p:
        raise ArithmeticError(why)


def times(a, b):
    return (a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0])


def scale(a, n, phase=0):
    r, i = n*a[0], n*a[1]
    return ((r, i), (-i, r), (-r, -i), (i, -r))[phase % 4]


def plus(a,b):
    return (a[0]+b[0], a[1]+b[1])


def put(poly, key, value):
    key = tuple(sorted(key))
    new = plus(poly.get(key, ZERO), value)
    if new == ZERO:
        poly.pop(key, None)
    else:
        poly[key] = new


def insert(out, poly, scalar=1):
    for key, value in poly.items():
        put(out, key, scale(value, scalar))


def multiply(left, right):
    out = {}
    for a, va in left.items():
        for b, vb in right.items():
            put(out, a+b, times(va,vb))
    return out


# The displayed two-letter Pauli words are padded with identities.
table = {}
for x in 'IXYZ':
    table[x,x] = ('I',0)
    table[x,'I'] = table['I',x] = (x,0)
for x,y,z in ('XYZ','YZX','ZXY'):
    table[x,y],table[y,x] = (z,1),(z,3)


@lru_cache(None)
def pauli(p,q):
    a,b = table[p[0],q[0]],table[p[1],q[1]]
    return a[0]+b[0],(a[1]+b[1])%4


def gamma_single(out, rest, value, first, second, scalar):
    # Accumulate scalar * (2D Gamma) by the ordered matrix-unit formula.
    p,i,j = first
    q,a,b = second
    for active,left,right,s,t in ((j==a,p,q,i,b),(i==b,q,p,a,j)):
        if active:
            label,angle = pauli(left,right)
            if label == 'II':
                if s == t:
                    put(out,rest,scale(value,scalar,angle))
            else:
                put(out,rest+((label,s,t),),scale(value,scalar,angle))
    put(out,rest+((p,i,b),(q,a,j)),scale(value,-scalar))
    put(out,rest+((p,a,j),(q,i,b)),scale(value,-scalar))


def gamma(poly, linear, d):
    result = {}
    for mon,co in poly.items():
        for term,val in linear.items():
            check(len(term)==1,"linear second argument")
            for i,factor in enumerate(mon):
                gamma_single(result,mon[:i]+mon[i+1:],times(co,val),
                             factor,term[0],F(1,2*d))
    return result


def minus_l(poly,d):
    result = {}
    for mon,val in poly.items():
        check(1<=len(mon)<=2,"degree")
        put(result,mon,scale(val,len(mon)))
        if len(mon)==2:
            gamma_single(result,(),val,mon[0],mon[1],F(-1,d))
    return result


def inverse(poly,d):
    # At degree two, modulo degree one, -L=2I+(S_bra+S_ket)/D.
    # The two exchanges are commuting involutions. Invert in their four
    # joint eigenspaces and solve the degree-one remainder by identity.
    sol = {}
    for mon,val in poly.items():
        if len(mon)==1:
            continue
        (p,i,j),(q,a,b) = mon
        check(p!=q and p!='II' and q!='II', "nonzero two-label sum")
        for s,t in product((-1,1),repeat=2):
            v = scale(val, F(d,4*(2*d+s+t)))
            for row, col in product((0,1),repeat=2):
                h,u = (i,a) if not row else (a,i)
                l,w = (j,b) if not col else (b,j)
                put(sol,((p,h,l),(q,u,w)),scale(v,(s if row else 1)*(t if col else 1)))
    rest = dict(poly)
    insert(rest,minus_l(sol,d),-1)
    check(all(len(k)==1 for k in rest),"remaining linear part")
    insert(sol,rest)
    check(minus_l(sol,d)==poly, "formal Poisson equation")
    return sol


def cycles(p):
    blocks,seen = [],set()
    for j in range(len(p)):
        if j not in seen:
            block = []
            while j not in seen:
                seen.add(j)
                block.append(j)
                j=p[j]
            blocks.append(tuple(block))
    return blocks


@lru_cache(None)
def gram(d,l):
    # Independent evaluation by Haar twirling; no Gamma or L is used.
    perms = tuple(permutations(range(l)))
    inv = [tuple(p.index(j) for j in range(l)) for p in perms]
    matrix = [[F(d**len(cycles(tuple(p[j] for j in q)))) for q in perms] for p in inv]
    m = len(perms)
    a = [row+[F(i==j) for j in range(m)] for i,row in enumerate(matrix)]
    for i in range(m):
        check(a[i][i],"invertible permutation Gram matrix")
        a[i] = [x/a[i][i] for x in a[i]]
        for j in range(m):
            if j!=i:
                a[j] = [x-a[j][i]*y for x,y in zip(a[j],a[i])]
    g = tuple(tuple(row[m:]) for row in a)
    for i,j in product(range(m),repeat=2):
        check(sum(matrix[i][s]*g[s][j] for s in range(m))==int(i==j),
              "inverse Gram residual")
    return perms,inv,g


@lru_cache(None)
def expectation_monomial(mon,d):
    if not mon:
        return ONE
    perms,inv,g = gram(d,len(mon))
    # P_pi|v_1,...> = |v_pi(1),...>. The input factors are |j><i|.
    rhs = [int(all(mon[t][1]==mon[p[t]][2] for t in range(len(mon)))) for p in inv]
    total = ZERO
    for perm,row in zip(perms,g):
        coef = sum(a*b for a,b in zip(row,rhs))
        phase = 0
        for block in cycles(perm):
            tag = 'II'
            for w in block:
                tag,angle = pauli(tag,mon[w][0])
                phase += angle
            coef *= d if tag=='II' else 0
        total = plus(total,scale(ONE,coef,phase))
    return total


def mean(poly,d):
    value = ZERO
    for mon,co in poly.items():
        value = plus(value,times(co,expectation_monomial(mon,d)))
    return value


def linear(tag,weights):
    return {((tag,i,i),): (a,F(0)) for i,a in enumerate(weights) if a}


def verify(d, labels, offdiag):
    p,q,r = labels
    root = isqrt(d)
    check(root**2==d,"square dimensions")
    if offdiag:
        # Oriented column cycle detects imaginary signs lost by taking
        # traces of commuting diagonal input spectra.
        b1 = {((p,0,1),):ONE}
        t = {q:{((q,1,2),):ONE}, r:{((r,2,0),):ONE}}
    else:
        theta = (F(1,2),F(1,3),F(1,6))
        tangent = (F(1),F(-2),F(1))
        check(sum(tangent)==sum(a*b for a,b in zip(theta,tangent))==0,"purity tangent")
        b1=linear(p,tangent)
        t={q:linear(q,theta),r:linear(r,theta)}
    # For the cubic monomial in the scaled coordinates the contribution
    # of differentiating its first factor is D^(3/2) E[B1 t_q t_r].
    original = scale(mean(multiply(b1,multiply(t[q],t[r])),d),d*root)
    first,second = ZERO,ZERO
    branch = []
    for j,k in ((q,r),(r,q)):
        c2 = {}
        insert(c2,gamma(b1,t[j],d),d)
        b2 = inverse(c2,d)
        after1 = scale(mean(multiply(c2,t[k]),d),root)
        after2 = scale(mean(gamma(b2,t[k],d),d),root)
        check(after1==after2, "second integration by parts")
        first,second = plus(first,after1),plus(second,after2)
        branch.append(dict(labels=[p,j,k], terms_in_C2=len(c2),
                           terms_in_inverse=len(b2),after_first=list(map(str,after1)),
                           after_second=list(map(str,after2))))
    check(original==first==second,"two successive integrations")
    if offdiag:
        check(original!=ZERO,"nonzero oriented test")
    return dict(D=d,labels=labels,mode="column cycle" if offdiag else "purity tangent",
                original=list(map(str,original)),first=list(map(str,first)),
                second=list(map(str,second)),branches=branch)


def main():
    dims=(4,16,64,256)
    words=(('XI','IX','XX'),('XX','YY','ZZ'),('XI','YI','ZI'),('YI','XI','ZI'))
    rows=[]
    systems=0
    for d in dims:
        for p,q,r in words:
            check(pauli(p,q)[0]==r,"label sum")
            for i,j in product(range(RANK),repeat=2):
                inverse({((r,i,j),):ONE},d)
                systems+=1
            for i,j,a,b in product(range(RANK),repeat=4):
                inverse({tuple(sorted(((p,i,j),(q,a,b)))):ONE},d)
                systems+=1
            for offdiag in (False,True):
                rows.append(verify(d,(p,q,r),offdiag))
    check(any(x['original'][1]!='0' for x in rows),"imaginary tests required")
    check(any(x['mode']=='purity tangent' and x['original'][0]!='0' for x in rows),
          "nonzero real tests required")
    result = dict(scope="Post hoc checks of finite identities. No asymptotic claim is tested.",
                  arithmetic="Exact rational real and imaginary pairs",
                  labels="Two leading qubits, identities elsewhere. Ordered products give +1,-1,+i,-i.",
                  method="Formal generators to degree two. Full permutation Gram inverse to order three.",
                  test="Cubic monomial, derivative of first factor. Both ordered branches included.",
                  diagonal_spectrum=["1/2","1/3","1/6"], diagonal_tangent=[1,-2,1],
                  offdiagonal="F01(P) F12(Q) F20(R)",
                  dimensions=dims,formal_basis_equations=systems,
                  ordered_branch_checks=2*len(rows),two_step_checks=len(rows),
                  all_exact_residuals_zero=True, cases=rows)
    Path(__file__).with_name("ibp.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("Verified",systems,"formal inverse equations,",len(rows),
          "two-step integrations and",len(rows)*2,"branches.")


if __name__ == "__main__":
    main()
