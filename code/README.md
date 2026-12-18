# Programs

Every program runs from the repository root with

```
python3 -I -B code/<folder>/<name>.py
```

prints what it checks, and ends with `RESULT: PASS` or `RESULT: FAIL`. Its saved output is `code/outputs/<name>.txt`. Unless stated otherwise the programs use exact rational arithmetic (Python `fractions`, sympy, or the z3 solver for exact rational linear programs). Run times were measured on an ordinary laptop, one program at a time.

The programs of version 1.0 (folders `implementation_test`, `veto_bounds` except `opening_example_and_switch.py`, `large_electorates`, `full_program`, `quota_votes`, `institutions`, `robustness`, and `figures/retained_share_large_electorates.py`) are unchanged in version 2.0, and so are their saved outputs; their section, statement and equation numbers are those of version 1.0 (the README of the repository maps them to version 2.0). The programs of the new material use the section and statement numbers of version 2.0. Each of them runs several parts in turn and prints `part PASS` after each; the program passes only if every part passes.

## Programs of version 2.0 (new material)

### hull_test

- `hull_test_and_minimax.py`: Theorem 2.4 (necessity and sufficiency of the hull test, 7,200 + 7,200 exact deviation comparisons on random three-voter instances) and Theorem 2.5 (minimax equality by two linear programs in floating point; the mixing rule behind convexity, exact). Needs numpy, scipy. About 10 seconds.

### continuous_losses

- `worst_case_share.py`: Section 4 with checks. The example "Overpaying a high type" (exact); Theorem 4.3: the benchmark 1/125, the common-precision solution (sympy), the construction for eight precision vectors (floating point) and finite-type grid programs approaching 1/z(K) (floating point, meshes up to 1/40 for two voters and 1/10 for three); the threshold K*(T, tau), the kinks of Figure 3, the regions, general pass functions and lotteries; Theorem 4.4 (exact without checks, floating point with checks). Needs numpy, scipy, sympy. About 40 seconds.
- `grid_bounds_and_fixed_offers.py`: Section 4 without checks. The grid sandwich of Theorem 4.5 against Theorems 4.6 and 4.7 (exact with z3 on small grids, floating point on finer grids); the constructive refinement (floating point); the exact finite grid under a common precision (z3, 15 cases); no finite prior attains the worst case (exact); the algebra of Theorems 4.6 and 4.7 (sympy; the positivity test sampled at 5,000 exact points). Needs numpy, scipy, sympy, z3-solver. About 2 minutes.

### large_electorates_bayesian

- `rates_and_groups.py`: Corollary 4.9 and Theorems 5.1, 5.2 and 5.3 with exact Irwin-Hall formulas (the histogram rule exactly, rates in floating point), the example of a positive density whose virtual cost decreases somewhere, and the first two columns of a table of rates of the author's revised text, which this version does not print (mpmath). Needs numpy, scipy, sympy, mpmath. About 10 seconds.

### joint_laws

- `joint_laws.py`: Section 6. The priced formula of Theorem 6.1 against the primal program on 95 finite laws (floating-point linear programs); the counterexample without domination (exact recursion on trees, counting bound on cubic graphs, matching rule checked exactly); the singular law (closed forms with sympy, both constructions exact, linear programs in floating point). Needs numpy, scipy, sympy. About 15 seconds.

### financing

- `cutoff_financing.py`: Theorems 7.1, 7.2 and 7.4, Lemma 7.3 and Corollary 7.5. The two-voter example (exact brackets of the cutoff 1.240701519262..., the passage probability and 0.954375700242; identities of the proof with sympy; the payment rule in 30-digit arithmetic); the table of finite electorates for n = 2 to 128 (exact) and the comparison with Corollary 7.5 up to n = 256; the construction of Lemma 7.3 for three voters (floating-point discretization, not a proof). Needs numpy, sympy, mpmath. About 90 seconds.
- `power_laws_and_separation.py`: Theorems 7.6 and 7.7 (the examples exactly; the algebra of the two-ceiling inequality; slope bounds by adaptive quadrature; the payment construction for two power laws, numerical), Lemma 7.8 and the strict-separation example (closed forms with sympy against an independent mpmath quadrature). Needs numpy, scipy, sympy, mpmath. About 40 seconds.

### quota_evidence

- `quota_evidence.py`: Section 8. Theorem 8.2 against the full ballot program of Theorem 2.2 (48 exact comparisons with z3, 150 in floating point), Corollary 8.3 against the program and the printed interval update against the exact projection (20,000 instances, fractions), the examples of Theorems 8.4 and 8.5 with certificates over the whole continuum (z3), and Theorem 8.7 (fractions; a grid search over intensities as numerical evidence). Needs sympy, z3-solver, numpy, scipy. About 1.8 minutes.

### equilibrium_selection

- `reporting_equilibria.py`: Theorems 9.1 to 9.5. All mixed Bayesian reporting equilibria of two-voter games enumerated exactly; iterated strict dominance for three voters; Theorem 9.4 and the countable-message example; the lottery branch of Theorem 9.5 on random rational profiles. Standard library. About 35 seconds.
- `exact_attainment.py`: Proposition 9.6 and Theorem 9.7. The two-voter figure 95.43757 percent (exact), the optional-check mechanism for n = 2, 3, 4 (exact), the finite steps of the proof of Theorem 9.7 (exact), and strict room to vary prices (floating point, an illustration of an analytic claim). Needs numpy, sympy, scipy. About 60 seconds.

### coalitions

- `coalitions.py`: Theorems 10.1 to 10.5 and 10.7 (Theorem 10.6 is not tested). Both table mechanisms on the cost grid for 40 values of d (exact; the saved output lists every check), linear programs over all Bayesian-truthful rules (floating point), Theorem 10.3 and the sign of J (exact), the three-voter certificate of Theorem 10.4 (exact), Theorems 10.5 and 10.7 (2004/2461 exactly; ex post grid programs in floating point). Needs numpy, scipy, sympy. About 1.9 minutes.

### successive_votes

- `renewal_and_persistence.py`: Section 12. Propositions 12.2 and 12.4, Theorem 12.3 and the table of fiscal histories (exact; the upper bound also by an iterated linear program in floating point); Theorems 12.7, 12.8 and 12.9 on grids of parameters (exact promise graphs, every deviation); Theorem 12.10 against the known optima at r = 0 and r = 1 (floating point). Needs numpy, scipy, sympy. About 80 seconds.
- `history_bracket.py`: the bracket 0.651648 < rho* < 0.651655 of the example after Theorem 12.10 and the stationary share 3873/6023. Linear programs (scipy HiGHS) only find candidates; the lower bound is an exact rational vertex of the lower program, checked constraint by constraint, and the upper bound is exact weak duality with rational multipliers. No stored data are used: the program computes both certificates itself. A certificate cannot be shortened by sampling, so this program is longer than the others. Needs numpy, scipy. **About 2.6 minutes.**

### computation

- `protocols_and_undecidability.py`: the finite arithmetic of Theorems 13.2, 13.3 and 13.4 (the linear program of Theorem 2.2 in floating point; the Bellman value of the stopping option on random six-letter automata, exact). Needs numpy, scipy, sympy. About 45 seconds.

### veto_bounds (added in version 2.0)

- `opening_example_and_switch.py`: the fourth row of the three-voter table of the introduction, the overstatement 13/8 in the conclusion, and the quota switch example of Section 8 (no rule maximizes both passage probabilities). Standard library. About 1 second.

### figures (added in version 2.0)

Each script writes one figure to `paper/` from the formulas of the text, without time stamps (the same bytes on every run), checks the values it draws, and prints them. Needs numpy, matplotlib.

- `consent_regions.py`: Figure 1 (`paper/consent_regions.pdf`), the two-voter consent regions, and the numbers beside it (0.755, 78.81%, 2004/2461, 94.27%, 95.44%; exact where rational). About 5 seconds.
- `minimax_share.py`: Figure 3 (`paper/minimax_share.pdf`), the worst-case share of Theorem 4.3 for four voters and precisions 0, 2, 6, 12, with the kinks and 1/125. About 5 seconds.
- `financing_frontier.py`: Figure 4 (`paper/financing_frontier.pdf`), the two-voter shares against the budget per voter (claims rule, equal fixed offers, binding grand coalition), with 2004/2461, 0.954375700242 and 1873/2265. About 5 seconds.
- `history_thresholds.py`: Figure 5 (`paper/history_thresholds.pdf`), the thresholds b1 and b2 of Theorem 12.7 against persistence, with 15/16, 7/4, 2 and the crossing 15/8 at r = 4/7 (exact). About 5 seconds.

## Programs of version 1.0 (unchanged)

### implementation_test

- `linear_test_bruteforce.py`: Theorem 2, both halves, by brute force over reports and ballots: for a 2-of-3 majority, unanimity of three and a 2-of-3 majority with a required public voter, at four pairs of capacity and test, 480 random mechanisms satisfy the necessity inequality and 12 mechanisms built from the linear program have no profitable report or ballot deviation. Standard library. **Run time about 20 to 30 minutes; start it in the background.**
- `majority_positive_parts.py`: Section 3, "Why the distinction matters": positive parts everywhere give a false test for majority rule (3/4 instead of 27/8 at K = 3); the 27/8 mechanism is checked by brute force. Standard library. About 2 minutes.

### veto_bounds

- `three_voter_example.py`: Table 1 (introduction): every entry and the numbers 9/2, 5/2, 3/8, 13/8, by solving the design program from first principles; uniqueness of the layer averages; worst case over the prior class (4). Standard library. About 10 seconds.
- `edge_rents_and_recursion.py`: Theorem 4 against the direct program (150 random targets) and Theorem 5 in 60 random economies (contract, worst case over (4), random correlated priors, uneven evidence); equation (11); revealing the lottery; the regions (6). Standard library. About 6 minutes.
- `worst_prior_and_contrasts.py`: program (5) of Theorem 3 as one linear program (minimum and maximum exchange); Remark 1 (unequal gaps: 39/68 against 15/26, 64/69 against 92/99); non-uniqueness of profile probabilities in Table 1; the value 25/8 under average incentive constraints (Section 3). Standard library. About 5 seconds.
- `recursion_contract_certificate.py`: 1,608 veto instances: the recursion of Theorem 5, the contract of Section 6 profile by profile, the rents (7)-(8), the dual certificate of Appendix C; Table 2. Standard library. About 30 seconds.
- `full_program_veto_checks.py`: the program of Theorem 2 for private vetoes with separate payments at every profile: equals (9) in 320 instances; agrees with Theorem 4 on 3,240 fixed two-voter rules (605 feasible); minimum budget equals (17) in 84 cases. Needs z3-solver. About 80 seconds.
- `escrow_and_growth_examples.py`: Section 8: escrow against promised payments (K = 5/2, 3, 5), the payments of Table 2 and at a = 1/2 profile by profile, the growth bound (12). Standard library. About 1 second.

### large_electorates

- `threshold_limits.py`: Theorem 6: the identities of the proof (symbolic) and the limits (13)-(14) numerically up to n = 10^6 (floating point). Needs numpy, scipy, sympy. About 20 seconds.
- `figure1_values.py`: the points of Figure 1 and Table 4 in high-precision floating point, the limit 0.9082 and the closed form of (14) by completing the square, against numerical integration. Needs mpmath. About 70 seconds.

### full_program

- `full_program.py`: helper, not run by itself: the program of Theorem 2 for binary private losses in floating point (scipy).
- `quota_against_full_program.py`: Lemma 7, Theorem 8 and Section 11 against the full program (20 instances; 120 symmetric targets; random priors in (4)); labels of sizes q and q + 1; exact checks of Section 11 on 3,000 random instances and the switch example. Needs numpy, scipy. About 20 seconds.
- `target_budget_and_instruments.py`: Proposition 9 against the least budget of the full program (45 cases, bisection); the information threshold (2,000 exact cases); equation (18) (300 exact cases). Needs numpy, scipy. About 30 seconds.

### quota_votes

- `quota_reduced_program.py`: Theorem 8 and Section 11 in exact arithmetic: (15) equals the full program in 96 instances; the closed forms in 456 instances; the six vertices of the switch example; three extra-support cases. Needs z3-solver. About 75 seconds.
- `compulsory_checks.py`: Proposition 10 in 123 cases (n = 3, 4, every q, every checked set). Needs z3-solver. About 3.5 minutes.

### institutions

- `evidence_escrow_search.py`: Proposition 12 and the example of Appendix A; the candidate search against fine grids (300 one-dimensional and 120 two-dimensional instances); an instance with an irrational maximizer. Needs sympy, mpmath. About 1 minute.
- `sequencing_examples.py`: Section 15: the sequencing example with its Bellman margins and the exposure-to-reversal example. Standard library. About 1 second.

### robustness

- `interval_costs_examples.py`: Appendix B: the interval-cost test (21) on 60 random monotone step rules and the example "Overpaying a high type". Standard library. About 45 seconds.

### figures

- `retained_share_large_electorates.py`: draws Figure 1 (`paper/retained_share.pdf`) from (9) in floating point and prints the plotted values. Needs numpy, matplotlib. About 12 seconds.
