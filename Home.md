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
