# POUNCE wiki

POUNCE is a pure-Rust interior-point optimization solver for nonlinear, conic,
and global problems, drop-in compatible with Ipopt.

Canonical documentation lives at
[jkitchin.github.io/pounce](https://jkitchin.github.io/pounce/) and in
`docs/src/` in the repository. This wiki holds longer-form, measured guidance
that does not fit the reference manual.

## Pages

- **[Tuning POUNCE per problem](Tuning-POUNCE-per-problem)** — which of the 441
  solver options are actually worth setting, measured across the 47-problem
  Mittelmann NLP suite. How to diagnose your model first, a symptom-to-lever
  table, what each option measurably did, and worked examples reaching 9–14×.

- **[Recovering from a bad start](Recovering-from-a-bad-start)** — what to
  do when a solve fails because of *where it started*. Whether the starting
  point is even the cause, an atlas of the ways a start kills a solve, and an
  ordered ladder of recovery moves. Includes a feasible model that three
  trajectories agree is infeasible, and that solves in 4 iterations after one
  line of initialization.

- **[A hair's width times a cliff](A-hairs-width-times-a-cliff)** — two solvers
  both report `Optimal Solution Found` and disagree by 25% on a convex problem,
  where only one answer is possible. A one-variable problem you can check by
  hand shows the mechanism: interior-point solvers relax your bounds by a hair,
  and the cost of that is the width of the nudge times how hard your solution
  presses on the fence. Includes how we establish which answer is correct, and
  why this affects 8 of 138 problems rather than the general case.

- **[Why multistart misses solutions](Why-multistart-misses-solutions)** — the
  lore says a hundred random starts will turn up the alternative solutions to a
  large NLP. On a problem built to have exactly two minima, one a broad valley
  and one a narrow slot, uniform multistart at `n = 1000` would need about
  10^22 starts and deflation finds both in five solves. Why the hit rate is a
  *measure* rather than a coverage question, why it collapses exponentially in
  `n`, which of the six `find_minima` strategies survive that and which
  cannot, and the one scaling detail that makes deflation fail at its defaults
  on any discretised problem.
