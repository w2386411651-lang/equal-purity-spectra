"""Deterministic matrix checks for weighted Pauli Gram concentration.

Run from any directory using Python 3.10+ and NumPy. There is no sampling
of hidden states here. The tests check identities, not concentration.
"""
import os

for setting in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[setting] = "1"

from fractions import Fraction as F
from itertools import product
import json
from math import ceil
from pathlib import Path

import numpy as np


RATES = (F(1, 10), F(1, 4), F(1, 2), F(1869, 2500), F(4, 5))
SIZES = (1, 2, 3)
TOL = 2e-11
SINGLE = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]],
                   [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)


def require(b, name):
    if not b:
        raise ArithmeticError(name)


def peak(x):
    return float(np.max(np.abs(x)))


def adj(x):
    return x.conj().swapaxes(-1, -2)


def hermitian_norm(x):
    require(peak(x - x.conj().T) < TOL, "expected Hermitian matrix")
    return peak(np.linalg.eigvalsh(x))


def string(labels):
    p = np.ones((1, 1), dtype=complex)
    for j in labels:
        p = np.kron(p, SINGLE[j])
    return p


def budgets(d, k, q):
    yield "none_saturated", 1
    if k > 1:
        # For q <= 0.8 this falls strictly between the weight-one and
        # weight-two saturation thresholds for all tested dimensions.
        yield "mixed", ceil(d/q**3)
    yield "all_saturated", ceil(2*d/q**(2*k))


def gamma_check(P, U, projectors, V, A, r, theta):
    d = U.shape[0]
    t = len(theta)
    sqrt_r = np.sqrt(r)
    eig = np.asarray(theta)
    X = (U[:, :t] * eig) @ U[:, :t].conj().T
    m2 = float(eig @ eig)
    # Lie derivatives along the nonidentity Paulis divided by sqrt(d).
    # The identity generator commutes with X and contributes zero.
    L = P/np.sqrt(d)
    tangent = 1j*(L @ X - X @ L)
    jacobian = np.sqrt(d)*np.einsum("hij,aji->ha", tangent, P, optimize=True)
    B = jacobian.real * sqrt_r
    direct = (B.T @ B)/(2*d)
    # A second route uses the weighted commutator contraction formula.
    XP = (X @ P) * sqrt_r[:,None,None]
    Y = XP.reshape(len(P), -1)
    first = (Y @ Y.conj().T).real
    second = np.einsum("aij,bji->ab", XP, XP, optimize=True)
    # Independently regroup noncommuting products by the columns of U.
    m = len(r)
    gram_average = np.zeros((m,m))
    scalar_average = np.zeros((m,m))
    gram_residual = 0.0
    max_gram_deviation = 0.0
    for i in range(t):
        u = U[:,i]
        V_u = np.einsum("i,ija->ja", u, V, optimize=True)
        gram = d*(V_u.conj().T @ V_u)
        per_column = np.einsum("ij,ijab->ab", projectors[i], A, optimize=True)*d
        states = (P @ u)*sqrt_r[:,None]
        gram_residual = max(gram_residual, peak(gram - per_column),
                            peak(gram - states.conj() @ states.T))
        max_gram_deviation = max(max_gram_deviation, hermitian_norm(gram-np.diag(r)))
        gram_average += eig[i]**2*gram.real
        for j in range(t):
            overlaps = U[:,i].conj() @ (P @ U[:,j]).T
            v = overlaps*sqrt_r
            scalar_average += eig[i]*eig[j]*np.outer(v, v.conj()).real
    residuals = dict(
        jacobian_imaginary=peak(jacobian.imag),
        weighted_commutator=peak(direct - (first-second)),
        column_gram=gram_residual, weighted_first=peak(gram_average-first),
        weighted_second=peak(scalar_average-second),
        gamma_decomposition=peak(direct - (gram_average-scalar_average)),
    )
    require(max(residuals.values()) < TOL, "gamma identity")
    require(float(np.linalg.eigvalsh(direct)[0]) >= -TOL, "Gamma positivity")
    gap = hermitian_norm(direct - m2*np.diag(r))
    correction = hermitian_norm(scalar_average)
    require(gap <= m2*max_gram_deviation + correction + TOL, "triangle inequality")
    return dict(spectrum=list(theta), residuals=residuals,
                largest_column_gram_deviation=max_gram_deviation,
                weighted_gamma_deviation=gap, correction_norm=correction)


def check(P, U, projectors, costs, d, k, q, label, n):
    # Exact rational decisions at the cutoff before converting to double.
    weights = [min(F(1), F(n,d)*q**(2*w)) for w in costs]
    r = np.array([float(z) for z in weights])
    strong = sum(z == 1 for z in weights)
    m = len(P)
    require({"none_saturated": strong == 0, "mixed": 0 < strong < m,
             "all_saturated": strong == m}[label], "weight regime")
    R = float(r.sum())
    # V[i] has shape d by m and column a equal to sqrt(r_a/d) P_a e_i.
    V = P.transpose(2,1,0) * np.sqrt(r/d)
    A = adj(V)[:,None] @ V[None,:]
    diagonal = np.diag(r)
    gram_target = R/d*diagonal
    left = np.sum(A @ adj(A), axis=(0,1))
    right = np.sum(adj(A) @ A, axis=(0,1))
    choi = A.transpose(0,2,1,3).reshape(d*m,d*m)
    pt = A.transpose(1,2,0,3).reshape(d*m,d*m)
    # Regroup the transposed block matrix by Pauli labels. Every (a,b)
    # submatrix is a scaled transpose of a unitary, with known squared norm.
    by_label = pt.reshape(d,m,d,m).transpose(1,3,0,2)
    local_squared = by_label @ adj(by_label)
    blocks = np.outer(r,r)[:,:,None,None]/(d*d)*np.eye(d)
    choi_norm, pt_norm = hermitian_norm(choi), hermitian_norm(pt)
    residuals = dict(
        diagonal_sum=peak(np.einsum("iiab->ab", A)-diagonal),
        left_variance=peak(left-gram_target),
        right_variance=peak(right-gram_target),
        frame_identity=peak(np.sum(V @ adj(V),axis=0)-R/d*np.eye(d)),
        choi_norm=abs(choi_norm-R/d),
        transposed_blocks_squared=peak(local_squared-blocks),
        transposed_norm_violation=max(0.0, pt_norm-R/d),
    )
    require(max(residuals.values()) < TOL, "Gram block identities")
    spectra = [(1.0,), (0.5, 0.5)]
    if d >= 3:
        spectra.append((2/3, 1/6, 1/6))
    checks = [gamma_check(P,U,projectors,V,A,r,t) for t in spectra]
    max_err = max(max(residuals.values()), max(max(c["residuals"].values()) for c in checks))
    return dict(k=k, D=d, q=float(q), n=n, regime=label, number_saturated=strong,
                R=R, R_over_D=R/d, choi_norm=choi_norm,
                transposed_norm=pt_norm, residuals=residuals,
                gamma=checks, largest_absolute_residual=max_err)


def main():
    grid = []
    for k in SIZES:
        d = 2**k
        # A fixed Fourier basis multiplied on the left by quadratic phases.
        a = np.arange(d,dtype=float)
        U = np.exp(1j*(np.sqrt(2)*a[:,None]**2+2*np.pi*np.outer(a,a)/d))/np.sqrt(d)
        require(peak(U.conj().T @ U - np.eye(d)) < TOL, "column normalization")
        projectors = [np.outer(u.conj(),u) for u in U.T]
        labels = list(product(range(4),repeat=k))[1:]  # drop identity
        P = np.array([string(lab) for lab in labels])
        costs = [sum(j != 0 for j in lab) for lab in labels]
        for q in RATES:
            for label,n in budgets(d,k,q):
                grid.append(check(P,U,projectors,costs,d,k,q,label,n))
    report = {
        "scope": "Finite algebraic checks only. No inference about concentration or asymptotic sample counts.",
        "basis": "Deterministic Fourier matrix with left row phases exp(i sqrt(2) j^2).",
        "weights": "All nonidentity labels, r_a = min(1,n q^(2|a|)/D), R = sum r_a.",
        "budgets": "1, ceil(D/q^3) if k>1, ceil(2D/q^(2k)). For k=1 all labels have weight one.",
        "gamma": "W Gamma W from Lie derivatives versus weighted column Gram average minus overlap correction, W=diag(sqrt(r)).",
        "caution": "All-saturated examples are algebraic controls with large R/D. Small deviations from m2 diag(r) are not required.",
        "tolerance": TOL,
        "block_cases": len(grid),
        "gamma_cases": sum(len(x["gamma"]) for x in grid),
        "mixed_cases": sum(x["regime"] == "mixed" for x in grid),
        "largest_absolute_residual": max(x["largest_absolute_residual"] for x in grid),
        "largest_weighted_gamma_deviation": max(g["weighted_gamma_deviation"] for x in grid for g in x["gamma"]),
        "grid": grid,
    }
    Path(__file__).with_name("gram.json").write_text(
        json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k != "grid"},indent=2))


if __name__ == "__main__":
    main()
