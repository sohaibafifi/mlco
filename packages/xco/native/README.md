# XCO insertion kernel

`xco-native` evaluates TSP, CVRP and CVRPTW insertion policies in batches for training.
Install it from the repository root with `python -m pip install ./packages/xco/native`.
The build requires a C++17 compiler. The `xco` package can load, explain and
solve with an exported JSON rule without this extension.
