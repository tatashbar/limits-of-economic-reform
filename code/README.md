# Programs

Every program runs from the repository root with

```
python3 -I -B code/<folder>/<name>.py
```

prints what it checks, and ends with `RESULT: PASS` or `RESULT: FAIL`. Its saved output is `code/outputs/<name>.txt`. Unless stated otherwise the programs use exact rational arithmetic (Python `fractions`, or the z3 solver for exact rational linear programs). Run times were measured on an ordinary laptop. Section, statement and equation numbers are those of the paper, version 1.0.

## implementation_test

- `linear_test_bruteforce.py`: Theorem 2, both halves, by brute force over reports and ballots: for a 2-of-3 majority, unanimity of three and a 2-of-3 majority with a required public voter, at four pairs of capacity and test, 480 random mechanisms satisfy the necessity inequality and 12 mechanisms built from the linear program have no profitable report or ballot deviation. Standard library. **Run time about 20 to 30 minutes; start it in the background.**
- `majority_positive_parts.py`: Section 3, "Why the distinction matters": positive parts everywhere give a false test for majority rule (3/4 instead of 27/8 at K = 3); the 27/8 mechanism is checked by brute force. Standard library. About 2 minutes.

## veto_bounds

- `three_voter_example.py`: Table 1 (introduction): every entry and the numbers 9/2, 5/2, 3/8, 13/8, by solving the design program from first principles; uniqueness of the layer averages; worst case over the prior class (4). Standard library. About 10 seconds.
- `edge_rents_and_recursion.py`: Theorem 4 against the direct program (150 random targets) and Theorem 5 in 60 random economies (contract, worst case over (4), random correlated priors, uneven evidence); equation (11); revealing the lottery; the regions (6). Standard library. About 6 minutes.
- `worst_prior_and_contrasts.py`: program (5) of Theorem 3 as one linear program (minimum and maximum exchange); Remark 1 (unequal gaps: 39/68 against 15/26, 64/69 against 92/99); non-uniqueness of profile probabilities in Table 1; the value 25/8 under average incentive constraints (Section 3). Standard library. About 5 seconds.
- `recursion_contract_certificate.py`: 1,608 veto instances: the recursion of Theorem 5, the contract of Section 6 profile by profile, the rents (7)-(8), the dual certificate of Appendix C; Table 2. Standard library. About 30 seconds.
- `full_program_veto_checks.py`: the program of Theorem 2 for private vetoes with separate payments at every profile: equals (9) in 320 instances; agrees with Theorem 4 on 3,240 fixed two-voter rules (605 feasible); minimum budget equals (17) in 84 cases. Needs z3-solver. About 80 seconds.
- `escrow_and_growth_examples.py`: Section 8: escrow against promised payments (K = 5/2, 3, 5), the payments of Table 2 and at a = 1/2 profile by profile, the growth bound (12). Standard library. About 1 second.

## large_electorates

- `threshold_limits.py`: Theorem 6: the identities of the proof (symbolic) and the limits (13)-(14) numerically up to n = 10^6 (floating point). Needs numpy, scipy, sympy. About 20 seconds.
- `figure1_values.py`: the points of Figure 1 and Table 4 in high-precision floating point, the limit 0.9082 and the closed form of (14) by completing the square, against numerical integration. Needs mpmath. About 70 seconds.

## full_program

- `full_program.py`: helper, not run by itself: the program of Theorem 2 for binary private losses in floating point (scipy).
- `quota_against_full_program.py`: Lemma 7, Theorem 8 and Section 11 against the full program (20 instances; 120 symmetric targets; random priors in (4)); labels of sizes q and q + 1; exact checks of Section 11 on 3,000 random instances and the switch example. Needs numpy, scipy. About 20 seconds.
- `target_budget_and_instruments.py`: Proposition 9 against the least budget of the full program (45 cases, bisection); the information threshold (2,000 exact cases); equation (18) (300 exact cases). Needs numpy, scipy. About 30 seconds.

## quota_votes

- `quota_reduced_program.py`: Theorem 8 and Section 11 in exact arithmetic: (15) equals the full program in 96 instances; the closed forms in 456 instances; the six vertices of the switch example; three extra-support cases. Needs z3-solver. About 75 seconds.
- `compulsory_checks.py`: Proposition 10 in 123 cases (n = 3, 4, every q, every checked set). Needs z3-solver. About 3.5 minutes.

## institutions

- `evidence_escrow_search.py`: Proposition 12 and the example of Appendix A; the candidate search against fine grids (300 one-dimensional and 120 two-dimensional instances); an instance with an irrational maximizer. Needs sympy, mpmath. About 1 minute.
- `sequencing_examples.py`: Section 15: the sequencing example with its Bellman margins and the exposure-to-reversal example. Standard library. About 1 second.

## robustness

- `interval_costs_examples.py`: Appendix B: the interval-cost test (21) on 60 random monotone step rules and the example "Overpaying a high type". Standard library. About 45 seconds.

## figures

- `retained_share_large_electorates.py`: draws Figure 1 (`paper/retained_share.pdf`) from (9) in floating point and prints the plotted values. Needs numpy, matplotlib. About 12 seconds.
