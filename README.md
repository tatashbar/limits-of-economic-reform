# The Limits of Economic Reform: Political Implementability, Private Information, and Credible Compensation

**Work in progress.** This text is still being revised. The latest version is always in this repository: check here for updates.

The Limits of Economic Policy — Research Series, Paper I. Paper II: [The Limits of Rational Expectations: Belief Misspecification, Equilibrium Robustness, and Welfare](https://github.com/tatashbar/limits-of-rational-expectations). Paper III: [The Limits of Policy Counterfactuals: Partial Identification, Strategic Interaction, and Optimal Experimentation](https://github.com/tatashbar/limits-of-policy-counterfactuals).

Tohid Atashbar. Version 1.0, 18 December 2026. Not yet peer reviewed.
DOI: https://doi.org/10.5281/zenodo.25374272 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.25374273

## What this is

A paper (`paper/limits_of_economic_reform.pdf`, with its LaTeX source `paper/limits_of_economic_reform.tex`, one file with the reference list inside, and the figure `paper/retained_share.pdf` that it includes), eighteen programs that recompute the numbers of the paper and test its theorems on examples, and one helper module they share (`code/`), and their saved outputs (`code/outputs/`).

## The question

A government can afford to make everyone whole in a particular state and still be unable to promise passage of a reform in that state: a voter with a small loss can claim a large one, so the offer that wins a high-loss voter sets the price of honesty for a low-loss voter. How much of the gain from a reform is lost when voters know their own losses, compensation is paid only on adoption, and what can be paid is limited by the bills a successor government will honor? The paper answers this for a single reform voted on by a finite electorate under a monotone voting rule, in a selected equilibrium with truthful claims and sincere ballots in which a truthful claim must be optimal against every profile of the other voters' losses.

## Results and their status

Statement numbers are those of version 1.0.

1. **Lemma 1 (credible capacity).** A nonnegative vector of promised payments can be delivered exactly when its sum is at most a capacity K made of escrow and of the bills each successor would rather honor than default on or reverse. *Proved.*
2. **Theorem 2 (a linear test for any monotone voting rule).** Adoption probabilities are implementable if and only if a system of linear inequalities is feasible; a deviator's payoff enters through its positive part only when the deviator is decisive. Tests that let a known share of inflated claims pass are allowed. *Proved; tested by brute force over reports and ballots in exact rational arithmetic.*
3. **Theorem 3 (worst case as a finite program).** With binary losses and priors that bound the conditional odds of a high loss, the worst-case share of gains lost is the value of a finite program. *Proved; computed exactly as one linear program on examples.*
4. **Theorems 4 and 5 (private vetoes).** Feasibility reduces to inequalities on the edges of the lattice of high-loss sets. With a common gap between high and low losses and a common test, a recursion gives the sharp worst-case share of gains lost, and the worst prior has independent and identically distributed losses. Remark 1: with unequal gaps the independent prior need not be worst (worst retained share 39/68 against 15/26 at the independent prior). *Proved; tested exactly; the remark is an exact computation.*
5. **Theorem 6 (a threshold for checking claims).** In one growing economy the retained share tends to one, to (1/2)(1 + sqrt((beta - p)/(beta(1 - p)))) or to zero according to whether the pass rate of inflated claims lies below, at or above a critical value, with a Gaussian law near the threshold. *Proved; limits checked numerically in floating point.*
6. **Lemma 7 and Theorem 8 (quota votes).** For quota votes without checks the independent prior is worst and the problem reduces to a program of linear size. *Proved; Theorem 8 tested exactly, Lemma 7 against the full program in floating point.*
7. **Proposition 9 (minimum credible budget for a reliability target).** Closed form in the environment of Theorem 5. *Proved; tested exactly.*
8. **Proposition 10 (compulsory checks under a quota).** At the smallest feasible budget, compulsory checks of more voters than the quota make every quota vote fail; otherwise the value is unchanged. *Proved; tested exactly.*
9. **Theorem 11 (stationary political equilibrium).** In a finite game in which a reform can change the next agenda setter, a stationary equilibrium exists and a finite system tests it; the successor's payoffs are taken as given. An example shows a reform path that must pass through a step with negative current gains. *Proved; the example is checked exactly.*
10. **Proposition 12 (escrow and evidence).** A finite candidate search finds the best combination of escrow and checking intensity at linear prices. *Proved; tested against fine grids (exactly in one dimension, in 40-digit floating point in two).*

## What is known and is used as such

The probabilistic test of claims is the reduced form of probabilistic verification of Ball and Kattwinkel (2025). That private information can block agreement goes back to Myerson and Satterthwaite (1983) and Mailath and Postlewaite (1990); compensation of reform losers with private losses was studied by Mitchell and Moro (2006), Brusco and Hopenhayn (2007) and, for a privately informed group under unanimity or majority, by Dewatripont and Roland (1992); redistributive promises and the adoption of reform by Jain and Mukand (2003). Standard tools: the Charnes and Cooper (1962) transformation, the minimax theorem, Kakutani's fixed point theorem, existence of stationary equilibria in finite discounted stochastic games (Fink 1964), the one-shot deviation principle, and the monotonicity and envelope argument of Myerson (1981).

## Limits

All results are conditional on the selected truthful equilibrium with incentive constraints that hold for every profile of the other voters' types (with constraints that hold only on average the feasible set is larger and the numbers do not apply), risk neutrality, adoption-contingent transfers and the stated class of mechanisms and tests. The closed form of Theorem 5 needs a common gap between high and low losses and a common test. The large-electorate threshold is shown for one growing economy. The dynamic part takes the successor's payoffs as fixed inputs and uses fresh short-lived voters. Implementation in all equilibria, coalition deviations and the worst prior for unequal gaps are open.

## How to check

From the repository root, with Python 3 and the packages in `requirements.txt`:

```
python3 -I -B code/<folder>/<name>.py
```

Each program prints what it checks and ends with `RESULT: PASS` or `RESULT: FAIL`. `code/README.md` lists the programs, what each checks, its run time and its saved output in `code/outputs/`. `MANIFEST.sha256` lists a SHA-256 hash of every other file (text files hashed with LF line ends).

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Astra 6.3 (OpenAI) and Claude Fable 5.2 (Anthropic), along with his own AI modeling tool, Economic Modeling Studio ("The Studio"), https://github.com/tatashbar/Economic-Modeling-Studio, under the author's direction and step-by-step guidance. The author chose the problem, directed the work at each stage, decided which results to pursue and set the standards of verification. Under that direction the results, their proofs and the first version of the text were obtained with Astra; separate checks, made with Claude Fable 5.2, went through the proofs, recomputed the examples and the numbers in exact arithmetic and compared the cited results with their sources, and led to corrections (the summary of the main closed-form result was restricted to the hypotheses its proof uses, with a counterexample for unequal gaps; the solution concept was stated as holding for every profile of the other voters' types; two statements were given their full setting and one theorem an explicit hypothesis on the successor's payoffs; two results proved in the running text became numbered statements and several proofs were written out in full; the account of computational checks was replaced by the programs published with the paper; credits to earlier work were added and two references that could not be verified were removed). The author has read the statements of the results and followed the overall structure of the proofs, but has not checked every argument line by line. The line-by-line verification was delegated to a second AI system, Claude Fable 5.2, which checked the arguments in separate readings and corrected them where needed. The author is responsible for the content and for any errors. The results have not yet been peer reviewed.

See the section of that name in the paper.

## Licence

Text, data and saved outputs: CC BY 4.0. Programs: MIT.

> This repository is part of my **experiments** with [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio), using different AI models ([summary of all repositories](https://github.com/tatashbar/tatashbar/blob/main/REPOSITORIES.md)). I choose each problem, suggest how to attack it, and guide the work step by step. I follow the main reasoning, and accept it, reject it, or suggest another way. I usually do not read every line of the texts or the code, except in specific cases. So if you ask me later about a specific line, I will most probably need to go back and read it to refresh my memory. Any errors are mine. The results are not yet peer reviewed.
