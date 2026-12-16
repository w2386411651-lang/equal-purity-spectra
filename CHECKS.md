# Supplementary checks for noisy spectrum tests

These scripts preserve finite tests developed in a broader investigation of Haar-random quantum states. They check selected identities, inequalities and counterexamples. The [three-copy result](PROOF.md) is self-contained and can be checked without this suite.

## Run

Tested with CPython 3.12.14 and NumPy 2.3.5. Use a clean Python environment and run the following from the repository root.

~~~sh
python -m pip install -r requirements.txt
python -B reproduce.py
~~~

The runner first checks file hashes, copies the seven scripts to a temporary directory, executes each script there and compares the newly generated JSON with the reference files. Keep Python assertions enabled. Integer and text comparisons are exact apart from Python and NumPy version fields. Floating-point comparisons use relative tolerance $10^{-8}$ and absolute tolerance $10^{-10}$. Platform and library differences can change the byte comparisons. For a successful run check that every entry has `within_tolerance` set to true.

The heavier checks use dense matrices and can take longer on a small computer. Running an individual generator directly writes its own JSON next to the script. Use the runner to preserve the reference files.

| Script and data | What to inspect |
|---|---|
| [boundary](boundary_check.py) · [data](boundary.json) | Rational brackets for two entropy roots and 17,580 finite evaluations of a proposed upper estimate. The rate columns illustrate a candidate scaling law. |
| [upper](upper_check.py) · [data](upper.json) | 69,904 zero-sum Pauli triples, 486,000 sign comparisons and an exact permutation calculation of the third moment coefficient. |
| [overlap](overlap_check.py) · [data](overlap.json) | Four- and five-copy diagonalization and six-copy contraction for overlapping triples, with two channels and two spectra. |
| [flat](flat_check.py) · [data](flat.json) | Clipped channels and partial transposes in 30 finite examples. The finite probability bounds are all 1 and give no evidence for concentration. |
| [gram](gram_check.py) · [data](gram.json) | Matrix and gradient Gram decompositions, including a saturated control. |
| [ibp](ibp_check.py) · [data](ibp.json) | Exact complex rational tests of formal inverse equations and two successive integration-by-parts operations. |
| [stein](stein_check.py) · [data](stein.json) | Transfer identities and mixed moments using Haar projection through degree six. |

The tests were developed alongside the calculations. They are internal consistency checks. They cannot validate large-system limits, certify a hardware implementation or establish priority.
