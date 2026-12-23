#pragma once

#include <string>
#include <vector>

namespace xco {
using Route = std::vector<int>;
using Routes = std::vector<Route>;
enum class Problem { TSP, CVRP, VRPTW };

struct Solution {
  Routes routes; // Node zero is implicit, including for the TSP cycle.
  double objective;
  std::string json() const;
};

// Both the JSON executable and Python bindings use this in-memory interface.
struct Instance {
  Problem problem;
  int n;                                       // includes node zero
  std::vector<double> D, xy, hull, attributes; // attributes: demand [, ready, due, service]
  double capacity = 0;
  double tolerance = 0;

  static Instance parse(const std::string &json);
  void check();
  double distance(int i, int j) const { return D[i * n + j]; }
  double demand(int i) const { return attributes[i]; }
  double ready(int i) const { return attributes[n + i]; }
  double due(int i) const { return attributes[2 * n + i]; }
  double service(int i) const { return attributes[3 * n + i]; }
  double scale() const;
  Solution validate(Routes routes) const;
  Solution baseline(const std::string &name, int limit = 0) const;
};

class Rule {
  Problem problem;
  std::vector<double> tree;
  bool probability;
  bool tsp_impact = false;
  Rule() = default;

public:
  static Rule parse(const std::string &json);
  Solution solve(const Instance &instance) const;
};
} // namespace xco
