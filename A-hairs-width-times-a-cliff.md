# A hair's width times a cliff

*Why two solvers can both report "Optimal Solution Found" and disagree by 25% — and how to tell which one is right.*

---

## Start with a problem you can solve in your head

Minimize `100,000,000·x + x²/2`, subject to `x ≥ 0`.

You don't need a solver. The derivative is `1e8 + x`, which is positive everywhere in the feasible region, so the function is climbing the whole way. The lowest point is the left edge:

> **x\* = 0, and the minimum value is 0.**

The problem is strictly convex, which means it has exactly one bottom. There is no second answer to find.

Now hand the file to two solvers, both at their factory settings:

|                          | x returned  | objective    | what it printed          |
|--------------------------|-------------|--------------|--------------------------|
| **the truth**            | 0           | **0**        | —                        |
| POUNCE 0.11.0            | 2.8e-20     | 2.8e-12      | `Optimal Solution Found` |
| **Ipopt 3.14.20 / MA57** | **−1.0e-8** | **−0.99999** | `Optimal Solution Found` |

Ipopt returns roughly **−1** for a quantity that cannot go below **0**, and reports success while doing it.

This is not a bug report. Ipopt is an excellent solver, the behavior below is a deliberate and defensible design choice, and POUNCE does the very same thing when you ask it to. But it is a genuinely surprising failure mode, it is invisible unless you go looking, and it bites a specific and identifiable class of real models.

## First, kill the usual explanation

When two solvers disagree, the reflex is "they found different local minima." That's usually the right answer, and here it is definitely the wrong one.

Both of these problems — the toy above and the real ones below — are **convex quadratic programs**. Picture a single bowl. There is one lowest point, and every path downhill leads to it. There is no second valley to get stuck in.

So the disagreement isn't two solvers finding two legitimate answers. At most one of these numbers is the minimum. It's a question with a fact of the matter.

## Where the −1 comes from

Interior-point solvers dislike points sitting exactly on a boundary. Their arithmetic involves quantities that blow up as a variable presses against its limit, so essentially all of them nudge the fence outward by a hair before they start — a setting Ipopt calls `bound_relax_factor`, defaulting to about `1e-8`. Instead of `x ≥ 0` the solver quietly works on `x ≥ −0.00000001`.

This is a sensible thing to do, and it's why Ipopt is robust on the enormous range of models where you never notice it.

You can watch it happen. Ipopt's own output on our toy problem contains this line:

```
Variable bound violation:   9.9999090909090909e-09
```

It is telling you, right there in the log, that the point it returned sits outside the bounds you gave it. That line has been in the output the whole time. It is easy to overlook.

**But do not lean on that line, because it does not catch the real cases.** It reports violations of *variable* bounds only, and it is new in Ipopt 3.14 — before that the log said nothing at all. Ipopt's own documentation for `bound_relax_factor` warns about the half it does cover: *"the constraint violation reported by Ipopt at the end of the solution process does not include violations of the original (non-relaxed) variable bounds."* The other half has no line of its own. Ipopt relaxes the bounds on general constraint rows too, and the constraint violation it prints is measured against the relaxed rows — so it reads zero.

LISWET1, below, is exactly the case the line misses. Its default run prints

```
Constraint violation....:   0.0000000000000000e+00
Variable bound violation:   0.0000000000000000e+00
Overall NLP error.......:   6.2875890074445841e-11
EXIT: Optimal Solution Found.
```

and the answer is 25% below the true optimum. The tell is loud on the toy problem and silent on the real one.

And a printed zero is not always a measurement. POUNCE has a row with the same name in the same block, and through 0.10.0 it was a hardcoded constant — `0.00e+00` on every solve, including the ones where its own returned point sat outside the declared box. The placeholder had a rationale recorded next to it: an interior-point iterate is bound-feasible by construction, so the number is ~0 at convergence. It is bound-feasible for the box the solver was *handed*, after the widening, which is precisely the box this page is about not being the one you wrote. POUNCE measures it now, on both arms, and prints the violation against the model **as declared** — constraint rows as well as variable bounds, which is the half Ipopt has no line for — in bold red.

## The formula that explains everything

Here's the part worth remembering. There's a classical result that says: **the rate at which the optimal value improves when you loosen a constraint is that constraint's Lagrange multiplier.** Loosen everything by a width `δ`, and the answer shifts by roughly

```
    change in optimum  ≈  δ  ×  (sum of the multipliers)
```

Multipliers are just "how hard is the solution pressing against this constraint." So the damage from the fence-nudge is **the width of the nudge times how hard your solution is pushing on the fence.**

For a normal, well-scaled model, the multipliers are order 1:

```
    1e-8  ×  ~1   =   0.00000001      →  invisible, which is why we all do it
```

For our toy problem, the solution is pressing on `x ≥ 0` with a force of `1e8` — that's the slope of the objective:

```
    1e-8  ×  1e8  =   1               →  the entire answer
```

Same nudge. One idea explains both why every solver relaxes bounds *and* why it occasionally detonates. It isn't a hair's width that hurts you. It's a hair's width **times a cliff**.

## The same thing, on real problems

The Maros-Mészáros collection is a standard set of 138 convex QPs, published in 1997 with reference optimal values computed independently. Two of its members:

**LISWET1** — a curve-fitting problem with 10,002 variables and 10,000 constraints.

|                          | objective | error vs. published optimum |
|--------------------------|-----------|-----------------------------|
| published optimum (1997) | 36.12240  | —                           |
| POUNCE                   | 36.12240  | **2.2e-10**                 |
| Ipopt-MA57               | 27.12208  | **25%**                     |

**YAO** — same family, same story:

|                          | objective | error vs. published optimum |
|--------------------------|-----------|-----------------------------|
| published optimum (1997) | 197.7043  | —                           |
| POUNCE                   | 197.7043  | **2.7e-10**                 |
| Ipopt-MA57               | 196.1771  | **0.77%**                   |

Both solvers declared success on both problems. These models have thousands of constraints that the solution presses against simultaneously, and the multipliers add up — for LISWET1 they total about `1.6e9`. That's the cliff, and 1e-8 times it is a number you can see with the naked eye.

## How do we know POUNCE is the right one?

"It matches a file we call ground truth" is not much of an argument. Here are three checks that don't depend on trusting that file.

**1. Its answer is actually feasible; we checked against the raw problem data.** Take the solution POUNCE returns and test it directly against the original constraints — no solver involved, just arithmetic. (Computed from the problem data, note — not read off any solver's own bound-violation row.)

|                 | violation of variable bounds | violation of constraints |
|-----------------|------------------------------|--------------------------|
| POUNCE, default | **0.00e+00**                 | 2.1e-15 (rounding noise) |

The point is legitimately inside the feasible region. That establishes, from the data alone, that a value of 36.12240 is genuinely achievable.

**2. Note which direction the errors go.** Across the five problems we examined, we compared against two other solvers — ten reference values in total. **All ten fall below the published optimum. None is above.**

That one-sidedness is the fingerprint. Enlarging a feasible region can only ever *lower* a minimum — you've added options, never removed them. So a widened solver must undershoot, and can never overshoot. Meanwhile a solver that was broken in the ordinary ways — stopping early, drifting, misreading the model — would scatter errors in both directions. And note that a *lower* number on a minimization problem is not a better answer here: it's only reachable from a point outside the feasible set. Ipopt's own log, as we saw, confirms its point is outside.

**3. We can reproduce the failure on demand.** This is the decisive one. POUNCE has the same bound-relaxation knob; it's just off by default. Switch it on at Ipopt's setting:

| problem | POUNCE default | POUNCE with widening | Ipopt     | agreement        |
|---------|----------------|----------------------|-----------|------------------|
| LISWET1 | 36.12240       | **27.12205**         | 27.12208  | 1.1e-06 relative |
| YAO     | 197.7043       | **196.17710**        | 196.17712 | 1.0e-07 relative |

Turning the nudge on reproduces Ipopt's answer to six or seven significant figures — on problems where the two solvers otherwise differ by 25% — and the resulting point sits exactly `1.00e-08` outside the constraints, the width of the nudge, on the nose.

That converts "we think the bound relaxation explains the gap" into "we can switch the gap on and off at will." The mechanism isn't inferred. It's controlled.

We can even check the size against the formula. Predicting the shift as `δ × Σ multipliers`:

| problem         | actual shift  | predicted | ratio     |
|-----------------|---------------|-----------|-----------|
| the toy problem | −1.0000000000 | −1.0      | **1.000** |
| YAO             | −1.527        | −1.532    | 1.00      |
| LISWET12        | −64.72        | −65.97    | 0.98      |
| LISWET7         | −107.65       | −114.60   | 0.94      |
| LISWET1         | −9.00         | −15.89    | 0.57      |

The formula is exact on the toy problem and a solid upper bound on the real ones — always in the right direction, never overshooting. That's expected: the multiplier gives the *initial* rate of improvement, and on these problems the curvature of the objective claws part of it back as you move. It predicts the scale, not the last digit.

## Turning it off in Ipopt

All of this is a setting, so the obvious question is whether you can just change it. You can. Ipopt exposes the same knob under the same name, and `bound_relax_factor 0` — one line in an `ipopt.opt` file in the working directory — makes it return POUNCE's answer.

Measured on Ipopt 3.14.19 / MUMPS:

| problem         | true / published | Ipopt default      | Ipopt `bound_relax_factor 0` |
|-----------------|------------------|--------------------|------------------------------|
| the toy problem | 0                | −0.99999           | **9.1e-06**                  |
| LISWET1         | 36.12240         | 27.12208 (25% low) | **36.12999** (2.1e-04 rel.)  |
| YAO             | 197.7043         | 196.17712 (0.77%)  | **197.70426** (2.1e-07 rel.) |

The 25% error becomes four correct digits and the 0.77% becomes seven. What remains on LISWET1 is ordinary convergence, not relaxation — the returned point is inside the original bounds either way. (POUNCE's default reaches ten digits on both; it also still carries `bound_relax_factor = 1e-8` on its *nonlinear* arm, for Ipopt compatibility. The problems on this page are convex QPs, which is the arm where POUNCE defaults to `0`.)

**`honor_original_bounds` is not this fix**, and it is the option people reach for first — it was Ipopt's default through 3.13 and was switched to `no` in 3.14.0. It projects the *returned* x back inside your bounds after the fact; it does not change which problem was solved. Two consequences, both measured:

- On the toy problem it returns `x = 0`, which looks right, while the objective reported next to it is still `−0.99999` — the value at the unprojected point. You get a point and an objective that do not correspond to each other.
- On LISWET1 it changes nothing at all: the answer stays `27.12208`. The pressure there is on general constraint rows, and projection only touches variable bounds.

`bound_relax_factor` changes the problem being solved. `honor_original_bounds` edits the output.

**And it is not free.** The relaxation exists for robustness on models that start on or press against their bounds, and switching it off moves iteration counts in both directions — across POUNCE's own convex fixture corpus, swept at `bound_relax_factor=0` against the default, lines move by tens of percent each way. LISWET1 and YAO converge fine without it. That is a reason to test the knob on your model, not a reason to assume it is a free improvement.

## The important caveat: this is a narrow class

It would be easy to over-read all of this, so let's be clear about scope.

Across a full benchmark sweep of **1,327 problems** spanning nonlinear programs, LPs, QPs, optimal power flow, and process models, POUNCE and Ipopt-MA57 are close to evenly matched. POUNCE reaches a strict optimum on 1,285 of them and Ipopt on 1,241 — a real but modest edge — and on the problems both solve, the geometric-mean speed difference is **1.0×**. Dead even.

Within the 138-problem Maros-Mészáros set, **8 problems** are affected by the effect described here. The other 130 agree to the digits you'd expect.

So this is not "POUNCE beats Ipopt." It's a specific interaction between a universal implementation convenience and a specific structure: **models where a large number of constraints are active at once and pressed hard.** Curve-fitting problems with shape constraints, like the LISWET family, are the classic example. If your model looks like that, the effect is worth knowing about. If it doesn't, you'll never see it.

## What to take away

1. **"Optimal Solution Found" means the solver's convergence test passed — not that the answer is right.** Those are different claims, and on this class of problem they come apart.
2. **The bound-violation line in the log is a tell, but only for variable bounds.** When the pressure is on general constraint rows — which is the usual case on real models, LISWET1 included — every violation Ipopt prints reads zero. A clean log is not evidence.
3. **If your model has many tightly active constraints, try `bound_relax_factor=0` and see whether your answer moves.** The option has the same name in both solvers: POUNCE defaults to `0` on its convex path, Ipopt defaults to `1e-8`. If the answer moves a lot, it was the fence-nudge, and the unrelaxed answer is the one you want. Do not substitute `honor_original_bounds` — it hides the symptom on variable bounds and does nothing for constraint rows.
4. **Convex problems have one answer.** When two convex solvers disagree, don't reach for "different local minima" — that's not available. Someone is wrong, and it's a decidable question.


