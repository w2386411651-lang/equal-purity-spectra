# Distinguishing equal-purity spectra with three copies

[中文说明](README.zh-CN.md) · [Derivation](PROOF.md) · [Exact certificate](three_copy.py) · [Supplementary checks](CHECKS.md)

**Research note for public review · 16 December 2026.** Consider two candidate spectra for a pair of qubits. Each has the same purity. We choose one with equal odds and prepare three copies in a single unknown Haar-random basis. Each qubit is independently depolarized with known retention $u$ or $v$. How well can any joint measurement identify the spectrum?

One or two copies give exactly even odds. With three copies, only the **product of the retentions** $t=uv$ and the **third-moment difference** $\delta=|\sum_i p_i^3-\sum_i s_i^3|$ enter the optimal average success probability.

$$
P_3^\star=\frac12+\frac{\delta\,t^2}{60}\left(15+2t+3|1-2t|\right).
$$

The same measurement basis works across all noise levels. For different third moments, the optimal decisions on two subspaces switch when $uv$ crosses $1/2$.

### A concrete pair

Take $(1/2,1/2,0,0)$ and $(2/3,1/6,1/6,0)$. Both purities are $1/2$, but the third moments differ by $1/18$.

| Retentions $(u,v)$ | Best success with three copies |
|---|---:|
| $(0,1)$ | $1/2$ = 50% |
| $(1/2,1)$ | $68/135$ ≈ 50.37% |
| $(1,1)$ | $14/27$ ≈ 51.85% |

Even in the noiseless example, the advantage over guessing is small.

### Reproduce the exact result

Run the following from the repository root with Python 3.12. The core check uses only the standard library.

~~~sh
python -I -B three_copy.py
~~~

The script builds six-qubit permutation matrices, verifies their local noise scaling and computes all joint multiplicities using integer products and rational traces. It verifies the trace norm on the entire interval by checking the endpoints of each affine piece. To evaluate another pair, pass exact rational entries to the function below.

~~~python
from fractions import Fraction as F
from three_copy import success

p = (F(1, 2), F(1, 2))
s = (F(2, 3), F(1, 6), F(1, 6))
print(success(p, s, F(1, 2), 1))  # 68/135
~~~

[Seven optional numerical and algebraic checks](CHECKS.md) document related work on noisy spectral tests. They require NumPy. They are separate from the proof above.

### Scope and provenance

The model assumes equal priors, two qubits per copy, one common complex Haar eigenbasis, known independent local depolarizing channels and unrestricted joint measurements. All results here are mathematical or classical computations. No quantum device was used. This release makes no claim of priority, peer review or a general asymptotic law.

Ruoyu Liu initiated the project. OpenAI Codex developed the mathematical arguments, wrote and ran the checks, and drafted this note. Independent human verification is pending. Reports of a counterexample, a different derivation or earlier work on this exact model are welcome.
