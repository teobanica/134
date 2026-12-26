# Turning points of the Lieb branches in a flowing rubidium gas

**Teo 2.2 and GPT 6.3** (December 2026)

[Read the paper](134.pdf) (74 pages) · [LaTeX source](134.tex) · [Code and proof guide](code134/README.md)

## Can two turning energies identify the gas?

In the [smooth guide example](134.pdf#page=72), currents of 1,057, 9,412 and 40,758 particles per second give the same pair of hole readings when the coupling is adjusted. A third measurement separates the three candidates. On the particle branch, two readings at distinct drops always suffice.

We study a stationary, one-dimensional Lieb–Liniger gas at zero temperature. The atomic mass is known. The unknowns are the coupling $g$ and particle current $J$. A reading is the magnitude of the turning energy divided by the drop in potential energy per atom from the sonic point.

| Branches measured | What the readings determine |
| --- | --- |
| [One particle and one hole](134.pdf#page=19) | For any positive drops, every pair of ratios $1<a<b$ gives exactly one gas, with the particle ratio first. |
| [Two particles](134.pdf#page=68) | For $0<D_1<D_2$, every compatible pair determines the gas uniquely. The inverse is real analytic. |
| [Two holes](134.pdf#page=34) | For any two distinct positive drops, an open set of pairs admits at least three different gases. |

## Which particle readings are possible?

Fix the first ratio $a>1$ and write $\lambda=D_2/D_1$. The second ratio runs through the open interval

$$
b_\lambda(a)<b<a.
$$

The classical dispersion gives the lower boundary. For example, with $D_2=4D_1$ and $a=3$, the lower endpoint is about 2.142. A second ratio of 2.5 identifies a unique gas. A ratio of 2 is impossible. [Figure 5](134.pdf#page=69) plots this range.

The paper also studies the [phase slip barrier](134.pdf#page=31), the change of its closing exponent from 1 to 5/4, and the [driven rubidium experiment](134.pdf#page=69). The smooth guide above is a model calculation.

## Reproducing the calculations

Use Python 3 with NumPy, SciPy and mpmath. The interval proofs also use python-flint 0.9.0. From the repository root, the following commands reproduce the boundary curve, the smooth guide example and the unbounded part of the edge certificate.

~~~sh
cd code134
python3 boundary.py
python3 guide.py
python3 joint.py
~~~

The [computation guide](code134/README.md) lists the illustration programs, the six interval checks and their reference logs. Run the checks with assertions enabled. [Section 10](134.pdf#page=49) treats the finite interval and [Section 11](134.pdf#page=55) gives the overlapping estimates for large rapidities.

The figures and bibliography are embedded in the TeX file. Compile with pdfLaTeX until the contents and references are stable.

**MSC 2020** 82B23, 81V73.

