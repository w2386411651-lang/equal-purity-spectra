"""Small dense checks of the lower spectral edge lemma. Requires NumPy.

Run with Python 3.10+ from any directory. All diagnostics are finite-size.
No matrix identities from the other verification scripts are imported.
"""
import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

from fractions import Fraction
from itertools import product
import json
from math import factorial, log2
from pathlib import Path
import numpy as np


RATES = (25, 40, 55, 70, 80)  # percent retention
SIZES = (1, 2, 3, 4)
SEED = 20261212
TRIALS = 12
TOL = 1.0e-11
E_BITS = Fraction(1, 16)
PAULIS = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]],
                   [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)


def require(ok, msg):
    if not ok:
        raise ArithmeticError(msg)


def tensor(seq):
    out = np.array([[1]])
    for z in seq:
        out = np.kron(out, z)
    return out


def peak(z):
    return float(np.max(np.abs(z)))


def grams(h):
    # h[j] is rectangular. These are the two matrix Gaussian variances.
    return (np.sum(h @ h.conj().swapaxes(-2, -1), axis=0),
            np.sum(h.conj().swapaxes(-2, -1) @ h, axis=0))


def sigma(g, paulis, w):
    vecs = paulis @ g
    return (vecs.T * w) @ vecs.conj()


def check(d, k, rate, paulis, costs, signs, draws, m=0):
    q = Fraction(rate, 100)
    p0, p1 = (1 + 3*q)/4, (1-q)/4
    entropy = -float(p0)*log2(float(p0)) - 3*float(p1)*log2(float(p1))
    # Compare exact probabilities with 2^[-(1+eps)k] by raising to an
    # integer power. Keep the same test outside the entropy range.
    levels = [p0**(k-i)*p1**i for i in range(k+1)]
    p = np.array([float(levels[i]) for i in costs])
    if m:
        # In lexicographic Pauli order, each prefix occupies a contiguous
        # block of 4^m entries. Apply the threshold only to its marginal.
        require(0 < m < k, "reserve size")
        prefix = [p0**(k-m-i)*p1**i for i in costs[::4**m]]
        threshold = Fraction(1, 2**(k+m))
        keep_prefix = [x <= threshold for x in prefix]
        keep = np.repeat(keep_prefix, 4**m)
        limit = Fraction(k+m, k-m)
    else:
        limit = 1 + E_BITS
        ok = [w**limit.denominator * 2**(k*limit.numerator) <= 1 for w in levels]
        keep = np.array([ok[i] for i in costs])
    w = np.where(keep, p, 0.0)
    retained, dropped = float(w.sum()), float(p[~keep].sum())
    require(abs(retained + dropped - 1) < TOL and retained > 0, "mass")
    # A[i,j] is the image of the (i,j)-matrix unit under the subchannel.
    A = np.einsum("p,pai,pbj->ijab", w, paulis, paulis.conj(), optimize=True)
    C = A.transpose(1,2,0,3).reshape(d,d,d*d)  # j -> [A_1j ... A_Dj]
    E = A.transpose(1,0,2,3).reshape(d,d*d,d)  # j -> [A_1j;...; A_Dj]
    hleft, hright = grams(C)
    vleft, vright = grams(E)
    J = A.transpose(0,2,1,3).reshape(d*d,d*d)
    Jpt = A.transpose(1,2,0,3).reshape(d*d,d*d)
    roots = [float(np.sqrt(np.linalg.eigvalsh(g)[-1]))
             for g in (hleft, vright, vleft, hright)]
    v = d * float(w @ w)
    # In a Bell basis, conjugating the single-site swap by each Pauli
    # permutes its sole negative entry. Hence the local sign table is
    # the all-ones matrix minus twice the identity, up to a row order.
    analytic = [v**0.5, v**0.5, d * float(w.max()), peak(signs @ w)]
    matched = dict(
        horizontal_left=peak(hleft - v*np.eye(d)),
        vertical_right=peak(vright - v*np.eye(d)),
        vertical_left=peak(vleft - J @ J.conj().T),
        horizontal_right=peak(hright - Jpt.conj().T @ Jpt),
        choi_spectrum=peak(np.linalg.eigvalsh(J) - np.sort(d*w)),
        partial_transpose_spectrum=peak(np.linalg.eigvalsh(Jpt)-np.sort(signs @ w)),
        roots=peak(np.array(roots)-np.array(analytic)),
        partial_trace=peak(np.einsum("iiab->ab", A) - retained*np.eye(d)),
    )
    full_pt = float(((1+q)/2)**k)
    matched["full_partial_transpose_norm"] = abs(peak(signs @ p) - full_pt)
    if m:
        # Reconstruct the clipped weights and the entire transposed Choi
        # spectrum as products of a prefix and an unrestricted suffix.
        front = np.array([float(x) if keep_x else 0.0
                          for x,keep_x in zip(prefix, keep_prefix)])
        tail = np.array([float(p0**(m-i)*p1**i) for i in costs[:4**m]])
        local_sign = np.ones((4,4)) - 2*np.eye(4)
        front_pt = tensor([local_sign]*(k-m)) @ front
        tail_pt = tensor([local_sign]*m) @ tail
        pt_bound = float(((1+q)/2)**m)
        matched["reserved_weights"] = peak(w - np.kron(front,tail))
        matched["reserved_partial_transpose_product"] = peak(
            signs @ w - np.kron(front_pt,tail_pt))
        matched["reserved_partial_transpose_norm"] = abs(peak(tail_pt)-pt_bound)
        require(peak(front_pt) <= retained+TOL, "prefix norm")
        require(roots[2] <= 2.0**(-m)+TOL, "reserved Choi bound")
        require(roots[3] <= pt_bound*retained + TOL, "retained mass bound")
    else:
        pt_bound = full_pt + dropped
    require(roots[3] <= pt_bound + TOL, "partial transpose inequality")
    require(roots[0] <= (d*float(w.max()))**0.5 + TOL, "collision inequality")
    # Check a Kraus output independently of evaluating the block tensor on g.
    # Also verify the deterministic identity-error spike for every draw.
    row = []
    spike = float(d*p0**k)
    for g in draws:
        nrm = float(np.vdot(g,g).real)
        clipped = sigma(g, paulis, w)
        full = sigma(g, paulis, p)
        direct = np.einsum("i,j,ijab->ab", g, g.conj(), A, optimize=True)
        matched["quadratic_form"] = max(matched.get("quadratic_form",0),
                                        peak(direct-clipped))
        require(np.linalg.eigvalsh(full-clipped)[0] >= -TOL, "order")
        eig = np.linalg.eigvalsh(full) * d / nrm
        sub = np.linalg.eigvalsh(clipped)
        require(float(eig[-1]) + TOL >= spike, "identity-error spike")
        row.append([float(eig[0]), float(eig[-1]), float(sub[0])*d/nrm,
                    peak(sub-retained)])
    require(max(matched.values()) < TOL, "matrix residual")
    # Integrate Tropp's rectangular Gaussian tails twice, union bounding
    # the row and column series, then symmetrize. The resulting upper
    # bound is intentionally reported even if it cannot beat probability 1.
    power = 2*k
    factor = (2*d * 2*(d+d*d))**(1/power)
    moment_bound = 2 * factor * (2**k * factorial(k))**(2/power) * max(analytic)
    probability = min(1.0, (2*moment_bound/retained)**power)
    return dict(
        k=k, D=d, q=float(q), entropy_bits=entropy, reserved_sites=m,
        prefix_threshold_bits_per_site=float(limit),
        entropy_above_one=bool(entropy > 1),
        chosen_cutoff_below_entropy=bool(entropy > float(limit)),
        retained_error_count=int(keep.sum()), retained_mass=retained,
        omitted_mass=dropped, variance_roots=roots, independent_roots=analytic,
        partial_transpose_upper_bound=pt_bound, identity_spike_lower_bound=spike,
        residuals=matched,
        sampled_ranges={key:[float(min(col)), float(max(col))]
                        for key,col in zip(("D_lambda_min_full","D_lambda_max_full",
                                          "D_lambda_min_clipped","gaussian_deviation"),
                                           zip(*row))},
        gaussian_moment_order=power, gaussian_Lp_bound=moment_bound,
        gaussian_markov_at_half_retained_mass=probability,
    )


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for k in SIZES:
        d = 2**k
        labels = list(product(range(4), repeat=k))
        costs = [sum(i != 0 for i in lab) for lab in labels]
        paulis = np.array([tensor(PAULIS[i] for i in lab) for lab in labels])
        signs = tensor([np.ones((4,4)) - 2*np.eye(4)] * k)
        # The same standard complex Gaussian inputs are used across q.
        draws = (rng.normal(size=(TRIALS,d))+1j*rng.normal(size=(TRIALS,d)))/2**0.5
        for rate in RATES:
            rows.append(check(d,k,rate,paulis,costs,signs,draws))
            if k in (3,4):
                rows.append(check(d,k,rate,paulis,costs,signs,draws,m=1))
    result = {
        "scope": "Finite dense matrix identities and sampled inputs only. No asymptotic or hardware validation.",
        "cutoff": "For m=0 retain individual Pauli errors of probability at most 2^(-17k/16). For m=1 retain prefixes on k-m sites of probability at most 2^(-k-m) and all suffix errors. No renormalization.",
        "reserved_grid": "Use k=3,4 and all five rates so that every prefix test has positive retained mass. The one-site reserve is a finite example only.",
        "partial_transpose_bounds": "For m=0 use ((1+q)/2)^k + omitted mass. For m=1 use ((1+q)/2)^m, also checking the stronger bound multiplied by retained mass.",
        "root_order": ["sqrt(D sum w^2) horizontal", "sqrt(D sum w^2) vertical",
                       "D max w", "norm of input-partial-transposed Choi"],
        "gaussian_deviation": "Operator norm of clipped channel on gg* minus retained mass times I.",
        "finite_bound": "Upper probability bound for Gaussian deviation at least half of retained mass. A value of 1 is inconclusive.",
        "spike": "D times largest full-output eigenvalue is at least ((1+3q)/2)^k. For q>1/3 a matching two-sided flatness assertion fails.",
        "seed": SEED, "draws_per_size_shared_across_rates": TRIALS,
        "cases": len(rows), "tolerance": TOL,
        "reserved_cases": sum(t["reserved_sites"] > 0 for t in rows),
        "largest_absolute_residual": max(max(t["residuals"].values()) for t in rows),
        "inconclusive_markov_cases": sum(t["gaussian_markov_at_half_retained_mass"] == 1.0 for t in rows),
        "grid": rows,
    }
    Path(__file__).with_name("flat.json").write_text(
        json.dumps(result,indent=2,allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="grid"},indent=2))


if __name__ == "__main__":
    main()
