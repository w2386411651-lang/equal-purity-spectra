# An exact three-copy test for two-qubit spectra

[Overview and code](README.md) · [中文说明](README.zh-CN.md)

## Statement

Let $p,s$ be probability vectors of length at most four, padded with zeros. Set $m_j(p)=\sum_i p_i^j$ and assume $m_2(p)=m_2(s)$. One of the two hypotheses is chosen with equal prior probability. We draw $U$ from complex Haar measure on $U(4)$ once, independently of the hypothesis. Under $p$, the state is $\rho_p=U\operatorname{diag}(p)U^\dagger$. Each of three independent preparations of that same state passes through $\mathcal D_u\otimes\mathcal D_v$, where

$$
\mathcal D_r(X)=rX+(1-r)\operatorname{Tr}(X)I_2/2,\qquad 0\le r\le1 .
$$

The observer knows the spectra and rates but has no side information about $U$ or the noise, and may measure all three outputs jointly. Put $t=uv$ and $\delta=|m_3(p)-m_3(s)|$. The optimal average success probability is

$$
P_3^\star=\frac12+\frac{\delta t^2}{60}\big(15+2t+3|1-2t|\big).
$$

The corresponding one- and two-copy probabilities are both $1/2$. All statements are averaged over the hidden basis. Redrawing it independently for every copy would instead make the averaged input a tensor power of $I_4/4$ for either hypothesis.

## 1. Averaging first

Write $M_j(p)=\mathbb E_U[\rho_p^{\otimes j}]$. The average success of any fixed binary measurement is its success on the two averaged states by linearity. We can therefore take the average before optimizing. By Schur–Weyl duality, the Haar average is in the span of permutations of the copies. It also commutes with every permutation. Thus the coefficients can be chosen constant on conjugacy classes. The Haar moment method is described by [Collins and Śniady](https://arxiv.org/abs/math-ph/0402073).

For a permutation $\pi$, the trace of its product with $\rho^{\otimes j}$ equals the product of the moments indexed by the cycle lengths of $\pi$. This follows by contracting indices around each cycle. The first two averages therefore agree across hypotheses, since their only moments are $1$ and the common purity. Applying the same noise channel preserves this equality.

For three copies let $F_i$ denote the three swaps of whole copies, and $C$ a three-cycle. With $d=m_3(p)-m_3(s)$ we have

$$
M_3(p)-M_3(s)=\frac{d}{360}\left(2I-4\sum_{i=1}^3 F_i+8(C+C^{-1})\right). \tag{1}
$$

Indeed, tracing against $I$, a swap and a cycle gives $0,0,d$, respectively. In the class-sum basis the coefficient matrix is

$$
\begin{pmatrix}
64&48&8\\
16&72&32\\
4&48&68
\end{pmatrix},
$$

which is invertible and maps $(2,-4,8)^\top$ to $(0,0,360)^\top$.

## 2. Why the two rates enter only as a product

Reorder the six qubits by site, with the three first-site qubits followed by the three second-site qubits. On a single site write $S_i$ for swaps of the three qubits, $V$ for a cycle and $J$ for the eight-dimensional identity. Thus $F_i=S_i\otimes S_i$ and $C=V\otimes V$. Define

$$
X_i=2S_i-J,\qquad D=V-V^{-1},\qquad
A=\sum_{i\ne j}X_i\otimes X_j,\qquad B=4D\otimes D .
$$

Three vectors in dimension two have zero completely antisymmetric component. The antisymmetrizer identity gives $V+V^{-1}=\sum_i S_i-J$. Expanding now yields $A+B$ for the bracket in (1).

Each $X_i$ is a sum of Pauli words nontrivial at exactly two positions, by the two-qubit swap identity. Each one-qubit partial trace of $D$ is zero because both cycles reduce to the same swap. Consequently each surviving Pauli word in $D$ is nontrivial at all three positions. Each nonidentity one-qubit Pauli acquires one retention factor. The noisy average difference is exactly

$$
\Delta=\frac{d\,t^2}{360}(A+tB).
$$

## 3. Joint spectrum and optimal decision

Here are the simultaneous eigenvalues and their multiplicities.

| $A$ | $B$ | Dimension | Eigenvalue of $A+tB$ |
|---:|---:|---:|---:|
| 6 | 0 | 16 | $6$ |
| −6 | 0 | 32 | $-6$ |
| −6 | 12 | 4 | $-6+12t$ |
| 18 | 12 | 4 | $18+12t$ |
| 6 | −12 | 8 | $6-12t$ |

For a direct algebraic verification, [three_copy.py](three_copy.py) constructs the permutation matrices, checks (1) by traces and verifies each local Pauli degree by partial traces. It checks that $A,B$ are real symmetric and commute. For each proposed eigenvalue $r$ of $A$ it constructs

$$
E_r(A)=\prod_{s\in\{-6,6,18\},\ s\ne r}\frac{A-sI}{r-s}.
$$

It verifies $(A-rI)E_r(A)=0$, and performs the same check for $B$ with roots $-12,0,12$. Lagrange interpolation gives $\sum_r E_r=I$. The joint multiplicities are the exact traces of products of these projectors. All matrix entries before the final divisions are integers.

One can also derive the table by decomposing the three-qubit permutation representation into four trivial and two standard representations of $S_3$. The character values on the identity, a swap and a cycle are $8,4,2$. Write $S=\sum_i S_i$. Then $S$ acts by $3$ on the trivial representation and $0$ on the standard representation, and

$$
 A=4S\otimes S-4(S\otimes J+J\otimes S)-4\sum_i S_i\otimes S_i+6I .
$$

Trivial times trivial and the two mixed products give the first two rows. Each standard times standard product splits into trivial, sign and standard under the simultaneous permutation action. The swap sum on these parts acts by $3,-3,0$. In a cycle eigenbasis the opposite cycle phases, paired across sites, give $D\otimes D=3$ on the trivial and sign parts. Equal phases give $-3$ on the standard part. This gives the last three rows, with four copies of the product representation.

Summing absolute eigenvalues gives

$$
\|A+tB\|_1=360+48t+72|1-2t|.
$$

For equal priors, the [Holevo–Helstrom theorem, Theorem 3.4](https://johnwatrous.com/wp-content/uploads/TQI.pdf#page=136) gives $P_3^\star=1/2+\|\Delta\|_1/4$, as claimed. Decide $p$ on the positive eigenspace of $\Delta$ and $s$ on the negative one. The kernel may be assigned either way. For nonzero $d$ and positive $t$, two subspaces with total dimension 12 exchange signs at $t=1/2$. The joint eigenbasis can stay fixed.

## 4. Example and limits

For $p=(1/2,1/2,0,0)$ and $s=(2/3,1/6,1/6,0)$, both purities are $1/2$. Their third moments are $1/4$ and $11/36$, giving $\delta=1/18$. The noiseless optimum is $14/27$. At $t=1/2$ it is $68/135$. Completely depolarizing just one of the two sites removes the three-copy advantage in this model.

This finite calculation imposes no hardware architecture. It gives neither a large-system copy complexity theorem nor a guarantee for a worst-case fixed basis. For broader context see [O’Donnell and Wright, Quantum Spectrum Testing](https://arxiv.org/abs/1501.05028).
