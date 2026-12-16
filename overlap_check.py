"""Post hoc finite checks of the three-copy statistic with fixed eigenbasis.

Python 3.10+ and NumPy. No Haar sampling, hardware, or SciPy. With k=2
the complete real nonidentity family has 90 ordered triples. Diagonalize
U_4 and U_5. For U_6 contract every pair of embedded Pauli monomials
without forming a 4096-square array. This covers all overlap sizes.
"""
import itertools
import json
import math
import os
import sys
from fractions import Fraction as F
from pathlib import Path

for env_key in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[env_key] = "1"
import numpy as np


def require(ok, what):
    if not ok:
        raise ArithmeticError(what)


def tensor(a, n):
    out = a
    for _ in range(1, n):
        out = np.kron(out, a)
    return out


def paulis():
    one = [np.eye(2), np.array([[0, 1], [1, 0]]),
           np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    ps = np.array([np.kron(a, b) for a in one for b in one])
    wt = np.array([int(i > 0) + int(j > 0) for i in range(4) for j in range(4)])
    family = []
    signs = []
    for a in range(1, 16):
        for b in range(1, 16):
            c = a ^ b
            if c:
                z = np.trace(ps[a] @ ps[b] @ ps[c]) / 4
                if z.imag == 0:
                    require(abs(z.real) == 1, "Pauli product")
                    family.append((a, b, c))
                    signs.append(int(z.real))
    require(len(family) == 90 and len(set(family)) == 90, "complete family")
    return ps, wt, np.array(family), np.array(signs)


def noisy(x, kind, q, eta):
    if kind == "global":
        return eta * x + (1 - eta) * np.eye(4) / 4
    # Independent marginal reset expansion, without Pauli coefficients.
    a = x.reshape(2, 2, 2, 2)
    left = a.trace(axis1=1, axis2=3)
    right = a.trace(axis1=0, axis2=2)
    single_resets = np.kron(left, np.eye(2)/2) + np.kron(np.eye(2)/2, right)
    return q*q*x + q*(1-q)*single_resets + (1-q)**2*np.eye(4)/4


def contracted(kernel, sigma):
    # Trace away the last slot repeatedly, retaining the original order.
    op = kernel
    b = [None] * 4
    for j in (3, 2, 1):
        b[j] = np.trace(tensor(sigma, j) @ (op @ op))
        op = np.einsum("aibj,ji->ab", op.reshape(4**(j-1), 4, 4**(j-1), 4), sigma)
    mu = op.item()
    b[0] = mu**2
    require(max(abs(z.imag) for z in [mu] + b) < 1e-14, "real moments")
    return float(mu.real), [float(v.real) for v in b]


def weights(n):
    # Given the first triple, count choices for a second triple
    # with exactly j common positions. These are exact probabilities.
    a = [F(math.comb(3, j)*math.comb(n-3, 3-j), math.comb(n, 3)) for j in range(4)]
    require(sum(a) == 1, "overlap probabilities")
    return a


def diagonalize(kernel, n):
    # Dense construction independent of the contraction formula.
    src = np.kron(kernel, np.eye(4**(n-3))).reshape((4,)*(2*n))
    u = np.zeros_like(src)
    for sites in itertools.combinations(range(n), 3):
        current = list(sites) + [j for j in range(n) if j not in sites]
        order = [current.index(i) for i in range(n)]
        u += src.transpose(order + [i+n for i in order])
    u = u.reshape(4**n, 4**n) / math.comb(n, 3)
    require(np.max(np.abs(u-u.conj().T)) < 1e-15, "Hermitian statistic")
    return np.linalg.eigh(u)


def spectral_moments(spectral, sigma, n):
    val, vec = spectral
    prob = (vec.conj() * (tensor(sigma, n) @ vec)).sum(axis=0)
    require(np.min(prob.real) > -1e-12 and abs(prob.sum() - 1) < 1e-12,
            "spectral probability")
    require(np.max(abs(prob.imag)) < 1e-14, "real probabilities")
    return float(val @ prob.real), float(val**2 @ prob.real)


def all_pairs_six(ps, family, coeff, sigma):
    # Direct full trace on all 20*90=1800 product monomials. For each
    # pair multiply six one-slot traces Tr(sigma P_i P'_i). No grouping
    # by j before computing contributions, and no use of contracted K_j.
    supports = list(itertools.combinations(range(6), 3))
    labels = np.zeros((len(supports), len(family), 6), dtype=int)
    for i, sites in enumerate(supports):
        labels[i][:, sites] = family
    labels = labels.reshape(-1, 6)
    scale = np.tile(coeff, len(supports))
    present = (labels != 0).astype(np.int8)
    local = np.einsum("ij,ajk,bki->ab", sigma, ps, ps)
    first = scale @ local[labels, 0].prod(axis=1) / len(supports)
    sums = np.zeros(4, dtype=complex)
    counts = np.zeros(4, dtype=np.int64)
    for start in range(0, len(scale), 48):
        block = slice(start, start+48)
        overlap = present[block] @ present.T
        trace = np.outer(scale[block], scale).astype(complex)
        for slot in range(6):
            trace *= local[labels[block, slot, None], labels[None, :, slot]]
        for j in range(4):
            mask = overlap == j
            sums[j] += trace[mask].sum()
            counts[j] += np.count_nonzero(mask)
    fractions = [F(int(v), len(scale)**2) for v in counts]
    require(fractions == weights(6), "direct overlap counts")
    empirical_b = sums / (counts / len(family)**2)
    require(np.max(abs(empirical_b.imag)) < 1e-14 and abs(first.imag) < 1e-14,
            "all-pair moments real")
    return (float(first.real), float(sums.sum().real / len(supports)**2),
            list(map(float, empirical_b.real)), list(map(int, counts)))


def main():
    ps, wt, triples, signs = paulis()
    q = F(1, 4)
    eta4 = ((1 + 3*q**4)**2 - 1) / 15
    eta = float(eta4)**0.25
    # Positive-diagonal QR of this integer matrix fixes the basis up
    # to roundoff. Column phases do not affect X.
    seed = np.array([[2+1j, 3, 1-1j, 2], [1, 2+2j, 0, 1j],
                     [2j, 1, 3+1j, 1], [3, -1j, 1, 4-2j]], dtype=complex)
    u, r = np.linalg.qr(seed)
    require(np.min(np.abs(np.diag(r))) > 1e-3, "nonsingular seed")
    u *= (np.diag(r) / abs(np.diag(r)))[None, :]
    states = {"p": [1/2, 1/2, 0, 0], "s": [2/3, 1/6, 1/6, 0]}
    sources = {name: (u * spec) @ u.conj().T for name, spec in states.items()}
    rows = []
    for kind in ("local", "global"):
        retain = float(q)**wt if kind == "local" else np.where(wt, eta, 1.)
        coeff = signs * retain[triples].prod(axis=1)
        kernel = sum(z*np.kron(ps[a], np.kron(ps[b], ps[c]))
                     for (a, b, c), z in zip(triples, coeff))
        for n in (4, 5, 6):
            spectral = diagonalize(kernel, n) if n < 6 else None
            for name, x in sources.items():
                sigma = noisy(x, kind, float(q), eta)
                y = np.einsum("ij,aji->a", x, ps)
                mu_pauli = (coeff * (retain*y)[triples].prod(axis=1)).sum()
                require(abs(np.trace(sigma)-1) < 1e-14, "trace of sigma")
                require(np.linalg.eigvalsh(sigma)[0] > 0, "positive sigma")
                mu, b = contracted(kernel, sigma)
                alpha = weights(n)
                second = sum(float(w)*v for w, v in zip(alpha, b))
                row = dict(channel=kind, spectrum=name, n=n,
                           overlap_probabilities=list(map(str, alpha)), B_0_to_3=b,
                           first_contracted=mu, second_by_overlaps=second)
                errors = [float(abs(mu-mu_pauli))]
                if n < 6:
                    first, sq = spectral_moments(spectral, sigma, n)
                    row.update(method="eigh of dense U_n", matrix_dimension=4**n)
                else:
                    first, sq, direct_b, counts = all_pairs_six(ps, triples, coeff, sigma)
                    errors.extend(abs(a-v) for a, v in zip(direct_b, b))
                    row.update(method="direct product traces on all ordered monomial pairs",
                               pair_counts_by_overlap=counts, direct_B_0_to_3=direct_b)
                errors.extend([abs(first-mu), abs(sq-second)])
                require(max(errors) < 1e-13, "absolute residual")
                require(abs(sq-second) < 1e-9*abs(second), "second moment relative residual")
                # For p at D=4, (X-I/4)^2=I/16. Its traceless Pauli
                # coefficients vanish. Contract these with y_P over
                # |P|=1 to isolate all triples of total weight 4, then
                # with all y_P to obtain the weight-6 sum as well.
                # Both cubic sums are zero, for every eigenbasis.
                relative_first = None
                if name == "p":
                    require(max(abs(first), abs(mu), abs(mu_pauli)) < 1e-13, "p zero mean")
                    errors.extend([abs(first), abs(mu), float(abs(mu_pauli))])
                else:
                    require(abs(first-mu) < 1e-9*abs(mu), "first moment relative residual")
                    relative_first = abs(first-mu)/abs(mu)
                row.update(first_direct=first, second_direct=sq, max_abs_residual=max(errors),
                           relative_first=relative_first,
                           relative_second=abs(sq-second)/abs(second))
                rows.append(row)
            del spectral
    data = dict(
        scope="Post hoc deterministic float64/complex128 checks, no Haar average or samples.",
        python=sys.version.split()[0], numpy=np.__version__, k=2, D=4,
        q=str(q), eta_fourth_power=str(eta4), eta=eta, spectra=states,
        basis="Common unitary from QR of fixed complex integer matrix in overlap_check.py",
        family_size=len(triples), family="All real zero-sum ordered triples of nonidentity Paulis",
        coefficients="epsilon_t times product of the three channel retention factors",
        overlap_formula="sum_j binom(3,j) binom(n-3,3-j) B_j / binom(n,3)",
        interpretation="B_j here conditions on the fixed X. B_0=mu_X^2. No eigenbasis averaging.",
        dense_cases=sum(r["n"] < 6 for r in rows), six_copy_cases=sum(r["n"] == 6 for r in rows),
        max_abs_residual=max(r["max_abs_residual"] for r in rows),
        first_error_rule="p has zero first moment at D=4. Check absolute error, leave relative error null.",
        max_relative_first_s=max(r["relative_first"] for r in rows if r["spectrum"] == "s"),
        max_relative_second=max(r["relative_second"] for r in rows), cases=rows)
    Path(__file__).with_name("overlap.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in data.items() if k != "cases"}, indent=2))


if __name__ == "__main__":
    main()
