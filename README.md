# Turning points of the Lieb branches in a flowing rubidium gas

These programs reproduce the numerical illustrations and interval proofs in the paper.
Run them from this folder with Python 3, NumPy, SciPy and mpmath installed.
Each writes to the terminal. No data downloads or network connections are used.

```sh
python3 turning.py
python3 sonic.py
python3 crossover.py
python3 phase.py
python3 triple.py
python3 readings.py
python3 matching.py
python3 scan.py
python3 experiment.py
python3 guide.py
python3 boundary.py
```

- **turning.py** supplies the solver and reproduces Tables 1 and 2, the reconstructions in Section 6 and the coordinates for Figure 2. Figure 1 uses the exact sonic curve. The program checks the differential identities, Hessian determinant and current derivatives at 18 states, then checks the sum rules on finite intervals.
- **sonic.py** compares the resolvent formula in Section 7 with direct and inverse energy differences. A separate analytic quadratic example checks the sign and normalization of the residue correction. The full gas calculation solves the complex rapidity equation and integrates the imaginary part of momentum across a barrier with a cubic term. It compares with an independent residue estimate from the real background.
- **crossover.py** inverts the two Laplace transforms and compares the limiting profile and first correction with direct solutions at three sonic rapidities. It prints Table 3 data and the two curves for Figure 3 as pairs of log10 drop and logarithmic slope.
- **phase.py** checks the classical phase slip identity, prints the four curves for Figure 4 at two quadrature orders for the finite gases and evaluates the logarithmic slope in the fixed Bernoulli energy crossover.
- **triple.py** computes the three solutions in Table 4 twice. It brackets each root using the four cuts reported in Section 9. The proof of the existence of multiple solutions is analytic. These decimal examples have no interval error bounds.
- **readings.py** evaluates the local change of sign near sonic rapidity 48.62 using resolvent columns. A stationary point is sought numerically in the vicinity of drop 59. There is no certified global threshold.
- **matching.py** checks the energy correction and the logarithmic current sensitivity in Section 10, Table 5. The overlap uses X = sqrt(L) and the bulk uses r = 0.7. Each displayed ratio tends to one. The two quadrature orders are 18q and 22q on the full interval.
- **scan.py** computes the sufficient local inequality K1 > M1 at 18,271 particle states in Section 10. It uses analytic derivatives of the resolvent and repeats the whole mesh at a higher quadrature order. A smaller test compares against five-point differences at fixed current and checks the sign of -jN-K1. These checks do not certify a continuum of parameters, and the script does not compute the existence constants in the inverse theorems.
- **boundary.py** generates the coordinates of the lower boundary in Figure 5 for the drop ratio 4. The proof uses the analytic formula.
- **experiment.py** evaluates Tables 6 and 7 and the four-speed fit in Section 12. Inputs are the printed speeds in Steinhauer (2016), the nominal frozen guide parameters in the paper and the listed sensitivity examples. Table 7 is a hypothetical smooth barrier. No measured spectra or spontaneous correlations are fitted.
- **guide.py** reproduces the three candidates and the third frequency in Table 8 at two quadrature orders. The known guide parameters generate the inputs. The inverse then uses only the first two drops and hole frequencies.

## Interval proofs for Sections 10 and 11

The separate certificate requires python-flint 0.9.0, NumPy and SciPy. It verifies the local particle inequality on the full region 0 < Q <= 16 and s > Q, including the unbounded last interval. It also encloses the sonic current at Q = 16. The proof and all analytic error budgets for this range are in Section 10.

```sh
python3 certificate.py 2
```

The optional integer is the number of worker processes. Two is the default. The script runs without external data. It writes its integer sample tables to a temporary directory, then deletes them. Allow a few hundred MB of temporary storage and several minutes or more, depending on the machine. On a machine with limited RAM, use one or two workers. Run with assertions enabled.

The trial linear solves use ordinary floating point numbers. Each discrete residual, quadrature error check and final polynomial inequality is verified by interval arithmetic. The program checks all 88 rectangles and prints a summary after success. The per-rectangle decimals are for inspection. The strict lower bounds used in the proof are checked before conversion to floating point. A full reference run is recorded in certificate-run.txt.

For Q >= 16 use the following commands with assertions enabled. Keep the files together and run each command in its own Python process.

```sh
python3 endpoint.py
python3 kernel.py
python3 middle.py 2
python3 joint.py
python3 far.py
```

- **endpoint.py** proves the numerical inequalities in Lemma 11.1. The nine quadratures and the bounds on the omitted powers are recomputed from scratch.
- **kernel.py** bounds the residuals in Lemma 11.3 by a change to Bernstein coefficients.
- **middle.py** verifies the bounded part of Proposition 11.4. The optional argument gives the worker count, which defaults to one. The columns give the initial interval index, the number of accepted subintervals in h, the rectangle count and a display approximation to the smallest lower bound. Index −1 denotes [0,1]. The code checks the bound before rounding.
- **joint.py** verifies the unbounded part of Proposition 11.4. It uses **hankel.py** to compute the profile expansion and its remainder. The remainder is added after polynomial evaluation. An assertion checks that the returned radius covers the full error budget. The bounded calculation imports the same test from this file and uses **hdata.py** to enclose the profile and its primitives. Both calculations include the limiting faces by continuity.
- **far.py** verifies Proposition 11.5 from the exterior series. It imports the quadrature from **endpoint.py**. The parameter t is n/s².
- The five corresponding run logs are included. The files are for inspection. None is used as input.

Theorem 11.6 combines the three overlapping regions. It uses the two earlier rubidium papers cited in the text, including their monotonicity results. Those earlier certificates are separate.

## Conventions

- Model.state(qh, branch, drop) returns B, X, Y, Q and s in dimensionless units. Use branch -1 for I and +1 for II, with strictly positive drop.
- Model.inverse(a, b, d1, d2, l1, l2) returns sonic rapidity and S/h. The inputs a and b are the two dimensionless secant slopes over the physical drop intervals [l1,d1] and [l2,d2] in Hz. Both lower endpoints default to zero. The brackets are chosen for the synthetic example with sonic rapidity 2 and S/h equal to 4 Hz.
- Section 8 uses the opposite sign for the variable nu, positive on I. Physical frequencies are ordinary Hz and physical wave numbers are inverse micrometres.
- Quadrature orders count points on the full rapidity interval before parity reduction. The 11 illustration programs include double precision calculations for the finite gas. Their numerical assertions are consistency checks. The interval proof runs separately.

Tested with Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and mpmath 1.3.0.

