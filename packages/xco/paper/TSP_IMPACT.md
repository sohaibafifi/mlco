# TSP impact study

The existing `residual-v2` study still trains the original 12-concept TSP
rules. `impact` is an opt-in comparison. It uses the same direct insertion
construction, the same two-stage optimizer, and the same 2-to-7-leaf schedule.
Only two features, the starting scores, the timing of regret, and the scale of
parameter perturbations change. A comparison with `full` therefore estimates
the combined effect of these changes.

## What an insertion can cost the other cities

For unvisited city $k$ and edge $e=(a,b)$ of the partial tour $T$, write
$D(k,e)=d(a,k)+d(k,b)-d(a,b)$ and $m(j,T)=\min_{e\in T} D(j,e)$.
The two additional columns are:

* `sharpness`: $D(k,e)/\min(d(a,k),d(k,b))$, defined as zero when the
  denominator is zero. This is a relative detour, not an angle in radians.
* `max_displacement`: the largest positive increase in $m(j,T)$ among the
  *other* unvisited cities if we replace $(a,b)$ by $(a,k)$ and $(k,b)$,
  divided by the instance mean nearest-neighbor distance. Use zero if no city
  is worse off. The scale defaults to one if every city has a coincident neighbor.

Only cities for which $e$ is a cheapest edge can suffer a cost increase.
For each such city, take the minimum of its second-best insertion cost and
its costs on the two proposed edges. A tied cheapest edge survives, so the
penalty in that case is zero. Both implementations compute these features
before choosing a move. The policy never undoes or refines an insertion.

## Training and controls

All 14 columns are available during both stages. Both initial leaves start
with the following score; all other coefficients and the intercept are zero:

```text
 3.00 regret + 5.00 on_hull + 0.15 tour_dist
-5.00 edge_excess - 4.00 crossings
-0.60 sharpness - 2.40 max_displacement
```

This score is a hand-designed prior. Report its own performance in addition
to the two classical controls. Keep the final DFO averages for **every**
seed 6 through 15. Use 512,000 fitting constructions per model and account
for predicate screening separately, as in [the main study](README.md).

```python
import xco
from pathlib import Path

folder = Path("outputs/tsp-impact-rules")
folder.mkdir(parents=True, exist_ok=False)
for seed in range(6, 16):
    model = xco.train_tree("tsp", arm="impact", optimizer="paired-dfo", seed=seed, workers=5)
    xco.save_rule(folder / f"impact-{seed}.json", model.construction, model)
```

Rebuild `./packages/xco/native` first. The instance problem is `tsp`; the
new JSON **construction** is `tsp_impact`. `xco.solve(..., backend="native")`
and `xco-native` read the same rules. These rules use edge position to break
rank ties in both implementations. Old `tsp` rules keep their original behavior.

For TSPLIB, average the 20 individual percentage gaps to the published optima
using rounded EUC_2D distances, then average the ten seed means. Do not remove
`pr107` or any other outlier. The TSPLIB panel and the original synthetic panels
had already been inspected before this experiment, so they are exploratory.
Use independent synthetic draws for confirmation. Paired intervals resample
both seed IDs and case IDs; compare the same IDs for both policies on every draw.

## Distribution-only follow-up

`impact_mixed` changes the geometry used to fit the coefficients and discover
new branches. It keeps the same 14 features, prior, perturbation scales, update
schedule and seeds as `impact`. The learner receives interleaved batches of:

* Uniform points on the unit square. Every third case matches the uniform arm
  exactly, including the city order.
* Five Gaussian clouds with uniform centers. The standard deviation of each
  instance is log-uniform from 0.01 to 0.08.
* Five parallel lines at x = 0, 0.25, 0.5, 0.75 and 1, with uniform y and
  Gaussian horizontal noise. Its standard deviation ranges from 0.0005 to 0.01.

Each 64-pair update therefore uses 22 uniform, 21 clustered and 21 line cases.
The two perturbations within each pair always see the same instance.

Before training the mixed arm, we set the primary comparison to **mean distance
against Regret on `fresh-clustered50`**. This panel has 2,048 new instances with
five Gaussian clouds and standard deviation 0.03. To isolate the effect of
changing the training distribution, also compare `impact_mixed` with `impact`
using identical seed and case IDs. Report both policies even when they trade
places across panels. Do not select one per instance or per panel.

| Panel | Cases | Role in the follow-up |
|---|---:|---|
| `tsplib` | 20 | Original TSPLIB panel, previously inspected |
| `transfer` | 19 | Larger TSPLIB instances, inspected after the uniform fits |
| `synthetic-20`, `synthetic-50` | 128 each | Original synthetic cases |
| `first-*` | 5,120 | First test stream, inspected before mixed training |
| `fresh-uniform20`, `fresh-uniform50` | 2,048 each | New uniform checks |
| `fresh-clustered50` | 2,048 | New primary comparison |
| `fresh-rounded50` | 512 | Integer coordinates 0–99, rounded EUC_2D distances |
| `fresh-lines50` | 512 | Five lines with horizontal standard deviation 0.005 |

The `transfer` panel contains all ordinary symmetric EUC_2D instances with
151–500 cities from the [TSPLIB archive](https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/ALL_tsp.tar.gz).
`linhp318` requires a fixed edge and repeats `lin318`'s coordinates. We excluded
it before scoring and kept `lin318` with its [published optimum](https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/TSP-BEST.html).

## Run the comparison

From the repository root:

```bash
# Installation check. One seed with a short budget, no performance claims.
bash packages/xco/paper/run.sh tsp-impact smoke --parallel 3

# Three sets of ten DFO fits from scratch, plus the prior and both controls.
bash packages/xco/paper/run.sh tsp-impact paper --parallel 8

# Evaluation only. Point --rules at a complete paper run, never a smoke fit.
bash packages/xco/paper/run.sh tsp-impact paper --parallel 8 --offline \
    --rules outputs/xco-paper/tsp-impact/paper/rules --out outputs/tsp-replay
```

The runner requires a fresh output directory. With `--rules` it checks the
budget, tree size and digest of every input before evaluating the panel. It
never trains missing models. `--offline` requires a populated cache. Use
`--synthetic-only` to exclude both TSPLIB panels. These commands do not change
`residual-v2`'s jobs, models or results.

A full run evaluates 33 rules and controls on each of 12,583 instances. The
native solver returns each tour after its last insertion. Python checks the tour
and recomputes its length. On the original 20 TSPLIB cases it also reconstructs
and explains the decisions of the learned rules and prior, rejecting a mismatch.

* `RESULTS.md` and `summary.csv` give all panel means. `full` is the original
  12-concept XCO. `initial` is the untrained scoring rule above.
* `comparisons.csv` gives signed differences, negative when the first method
  is better. The intervals use 2,000 paired, crossed bootstrap draws over seeds
  and cases. Secondary comparisons have no multiplicity correction.
* `seeds.csv` and `explanations.csv` give individual fit results. The latter
  includes feature sparsity, depth and mean explanation size on trade-offs.
* Each panel's `.npz` file contains case IDs, method IDs, reference costs,
  distances and ordered routes. The two leading route axes are method and
  case. City zero is implicit; trailing zeros pad shorter routes.
