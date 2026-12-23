# XCO in C++17

`xco-native` reads one JSON instance and either an exported XCO rule or the
name of a constructive heuristic. It constructs one solution, checks coverage,
capacity and service windows, then writes JSON to stdout. Route lists omit the
implicit start and return to node zero. The executable runs without Python.

## Build and run

To install both the executable and the Python extension with Python 3.11 or
3.12, run these commands from the repository root:

```bash
python -m pip install ./packages/xco/native
examples=packages/xco/examples
xco-native "$examples/cvrp50.json" --rule "$examples/cvrp50-21-seed6.json"
xco-native "$examples/cvrp50.json" --baseline generalized
xco-native "$examples/vrptw50.json" --baseline regret3
```

For a C++-only build, install the nlohmann/json headers (tested with 3.12.0)
and use CMake. If the headers are outside the compiler's search path, pass
`-DXCO_JSON_INCLUDE=/directory/containing/nlohmann` when configuring.

```bash
cmake -S packages/xco/native -B build/xco -DXCO_BUILD_PYTHON=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build/xco --config Release
build/xco/xco-native packages/xco/examples/cvrp50.json --baseline cw
```

| JSON problem | Rule construction | Native concepts | `--baseline` choices |
|---|---|---:|---|
| `tsp` | `tsp` | 12 | `farthest`, `regret` |
| `tsp` | [`tsp_impact`](../paper/TSP_IMPACT.md) | 14 | `farthest`, `regret` |
| `cvrp` | `cvrp_empty` | 21 | `farthest`, `regret`, `cw`, `generalized` |
| `cvrptw` | `cvrptw_empty` | 39 | `farthest`, `regret`, `regret3` |

`regret3` accepts `--limit N` for the vehicle-opening penalty. This does not
impose a hard fleet bound. The paper checks fleet compliance separately.

The [instance format](../README.md#constructions) supports Euclidean, rounded
`euc_2d` and explicit symmetric distances. The C++ rule loader maps named
subsets of the paper concepts to kernel columns. It accepts both scoring
conventions and standardized affine leaves. Unsupported constructions and
concepts produce errors. There is no fallback to another policy.

The training and inference kernels share a model-tree scorer and size their
workspaces from the input. Memory is quadratic in the number of nodes per
worker. The matrix indices must fit a signed 32-bit integer. The old 64-city,
100-customer and 200-customer buffers no longer constrain inference.

## From Python

Install `./packages/xco` as well. `xco.solve(case, rule, backend="native")`
checks the C++ result with the Python validator. `explain=True` also replays
the rule in Python and rejects a different route. To reuse a compiled rule
and an in-memory instance for a comparison:

```python
import xco
from xco import native

case = native.prepare(xco.load_instance("packages/xco/examples/cvrp50.json"))
model = native.load_rule("packages/xco/examples/cvrp50-21-seed6.json")
print(model.solve(case).objective)
print(case.baseline("generalized").objective)
```

The [paper runner](../paper/README.md#native-inference) uses this interface
for both learned rules and controls. Read the tie conventions before comparing
with archived Python predictions on rounded instances.
