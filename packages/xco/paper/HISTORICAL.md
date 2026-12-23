# Archived measurements before model-tree-v1

These runs used **different training protocols**. The table is retained for
historical reproduction only. Do not copy its results into the [current study](STATUS.md).
The exact old runner is in Git revision `aae5dbb`.

## Measured snapshot: full rules on published panels

These are **50 fitted rules** (ten seeds per configuration), **3,320 solutions**
and **428,730 scored decisions**. TSP uses fresh full-budget fits. CVRP reuses
the paired-DFO trees from the `23bce58` experiment. VRPTW uses the historical
32-concept initialization and the two-leaf trainer from `931a3cb`. Those warm
starts are distinct from the current paper runner's geometric initialization.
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
