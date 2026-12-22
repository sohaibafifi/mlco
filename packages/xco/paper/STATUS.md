# XCO paper: implementation and measured results

**Inference ends at the last insertion.** For each rule and instance the policy
uses one start and returns the route state it constructed. The validator checks
that state. It never changes it. There is no post-search, route repair,
augmentation or best-of-several selection. A fleet violation stays in the results.

`post_search: false` in the run manifest records this protocol. It is not a
solver option. CVRP and VRPTW choose the customer, route and position in one
move. They never construct a giant tour or use Prins’ Split to partition it.

A **decision-tree split** is a question in the scoring model, for example, “Does this move
open a new route?” A yes or no answer selects which linear formula scores the
move. During training, the CVRP trainer fits five more such questions. The VRPTW
paper model always keeps its one initial question. The separate
`train-vrptw --adaptive` training experiment can fit additional questions on synthetic
training cases. A saved tree never grows during inference.

## Implementation matrix

| Component | TSP | CVRP | VRPTW |
| --- | --- | --- | --- |
| Paper construction | Insert into a cycle, start at city 0 and its farthest neighbour | Start empty; rank all feasible insertions and route openings | Start empty; only open a route for a customer if no existing route fits |
| Training instances | 20 cities | 50 customers, capacity 40 | 50 customers, synthetic Solomon-like mixture |
| Objective | Tour distance | Total distance | Vehicle count first, distance second |
| Full scorer | 12 concepts, linear | 21 concepts, 7 linear leaves | 39 concepts, 2 linear leaves |
| Paired DFO budget per fit | 300 updates × 8 pairs | 4,000 × 64 pairs | 600 × 16 pairs |
| CMA-ES budget per fit | 300 generations × 16 candidates × 1 case | 4,000 × 16 × 8 | 150 × 16 × 8 |
| Retrained ablation | 11 concepts, `no_regret` | 20 concepts, `no_mutual` | 32 concepts, `no_impact` |
| Synthetic test cases | 128 each at sizes 20 and 50 | 128 at size 50 | 128 each at sizes 20 and 50 |
| Published panels | 20 TSPLIB | 27 A, 23 B, 10 X | 56 Solomon, 60 Homberger |
| Other package options outside the paper protocol | Append, generic model tree | Farthest-first insertion, merge | Farthest-first insertion, adaptive tree fitting, alternative training distribution |

Both optimizers support all three tasks. The runner exports the final rule, uses
all seeds 6–15 equally and includes farthest and regret insertion as separate
controls. It checks dataset and rule hashes, validates routes, and reports paired
comparisons and seed-level 95% intervals. The [protocol](README.md) lists the
additional CVRP split-screening work and the two VRPTW initialization options.
Interpretation compares each winning action against its runner-up. The runner
records trade-off size, concept use, coefficient sparsity, tree depth and the
frequency of ties, forced decisions and dominance.

## Measured snapshot: full rules on published panels

These are **50 fitted rules** (ten seeds per configuration), **3,320 solutions**
and **428,730 scored decisions**. TSP uses fresh full-budget fits. CVRP reuses
the paired-DFO trees from the `23bce58` experiment. VRPTW uses the historical
32-concept initialization and the two-leaf trainer from `931a3cb`. Those warm
starts are distinct from the paper runner's default zero initialization.
The old TSP and VRPTW models are excluded.

| Panel | Optimizer | Fleet valid / runs | Quality | Concepts per explanation | MSX coverage | Zero slopes | Leaves / max depth |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TSPLIB | Paired DFO | 200/200 | 4.12% gap | 3.84 | 94.67% | 0% | 1 / 0 |
| TSPLIB | CMA-ES | 200/200 | 5.20% gap | 3.86 | 96.63% | 0% | 1 / 0 |
| CVRPLIB A | Paired DFO | 177/270 | 3.58% gap on valid cases | 4.96 | 94.26% | 25.17% | 7 / 3.6 |
| CVRPLIB B | Paired DFO | 67/230 | 4.29% gap on valid cases | 4.16 | 89.38% | 25.17% | 7 / 3.6 |
| CVRPLIB X | Paired DFO | 100/100 | 6.06% gap | 5.41 | 97.19% | 25.17% | 7 / 3.6 |
| Solomon | Paired DFO (warm) | 560/560 | 457.6 vehicles | 12.88 | 99.74% | 19.23% | 2 / 1 |
| Solomon | CMA-ES (warm) | 560/560 | 455.3 vehicles | 13.36 | 99.74% | 19.23% | 2 / 1 |
| Homberger | Paired DFO (warm) | 600/600 | 747.7 vehicles | 12.97 | 99.79% | 19.23% | 2 / 1 |
| Homberger | CMA-ES (warm) | 600/600 | 748.4 vehicles | 13.45 | 99.77% | 19.23% | 2 / 1 |

Vehicle counts are the mean of ten panel totals. Gaps are means of per-seed
mean gaps. Explanation size counts named concepts only, conditional on a
trade-off (MSX). Coverage is the share of all scored decisions with a trade-off.
Interpretation covers all constructions, including fleet violations. Each seed
has equal weight, so mean maximum depth can be fractional. Every rule used all
its named concepts in a split or in at least one leaf. Thus **global concept
sparsity was 0%** even where many individual leaf coefficients were zero.

## What the evidence supports

- **VRPTW:** All 20 historical full-budget refits reproduced the archived
  parameters. All 2,320 route lists matched. The comparison covers warm-start
  performance; it does not establish a cold-start result.
- **CVRP:** Only 244 of 500 fixed-fleet A/B constructions used the prescribed
  fleet. The local solver and interpreter agreed on all 600 CVRPLIB constructions.
  Four local route lists differed from the Linux archive (`B-n34-k5` seeds
  9, 11 and 13, `B-n31-k5` seed 14). Distances and fleet counts were unchanged.
- **Pending:** A matched full campaign with both optimizers, the cold-start
  VRPTW arms, CVRP CMA-ES and all three retrained ablations. The runner includes
  these configurations; a smoke run checks the code paths only. Generalized
  Savings and parallel regret-3 were historical comparisons, not controls in the
  current runner. The measured panels have been examined before and should be
  described as retrospective.
