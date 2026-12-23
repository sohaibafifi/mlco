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
