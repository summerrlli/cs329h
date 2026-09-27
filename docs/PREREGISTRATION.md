# Pre-registration freeze

Frozen: 2026-09-27T15:18:37Z, before any H1-H4 analysis of steered data.

Plan: docs/PLAN_rev31.md, revision 31 of the pre-analysis plan, exported verbatim.
(On 2026-09-29 this in-repo copy replaced a link to the online original.)

Decision rules as frozen (PAP Section 3.6):

- H1: PCA of U(alpha) for all five levels, centred over alpha, after LAD alignment to
  U(0). Supported if the PC1 variance fraction is > 0.7 AND > the 95th percentile of
  the bootstrap noise floor.
- H2: cycle rate, held-out accuracy, mean sigma reported separately against alpha;
  non-directional.
- H3: supported if |Spearman rho| between alpha and the PC1 projection is > 0.9.
- H4: one-sided permutation test that non-neutral mean |shift| exceeds neutral;
  required for H1-H3 to be interpretable.
- Bootstrap: 1,000 resamples over pairs; Holm correction within hypothesis family.

Code state: commit 0bff08a.
