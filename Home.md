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
