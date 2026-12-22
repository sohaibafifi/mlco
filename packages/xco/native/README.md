# XCO insertion kernel

`xco-native` evaluates batches of empty-start CVRP and CVRPTW insertions for training.
Install it from the repository root with `python -m pip install ./packages/xco/native`.
The build requires a C++17 compiler. The `xco` package can load, explain and
solve with an exported JSON rule without this extension.
