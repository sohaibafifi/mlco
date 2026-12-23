#include "inference.hpp"
#include "insertion.hpp"
#include "time_windows.hpp"
#include "tsp.hpp"

namespace xco {
using namespace std;

void Instance::check() {
  auto valid = [](double x) { return x >= 0 && x < 1e100; };
  if (!indexable(n) || D.size() != size_t(n) * n) throw invalid_argument("Invalid instance size");
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      double d = distance(i, j);
      if (!valid(d) || distance(j, i) != d || (i == j && d != 0))
        throw invalid_argument("Expected finite nonnegative symmetric distances and zero diagonal");
    }
  }
  if (problem == Problem::TSP) {
    if (xy.size() != 2u * n || hull.size() != size_t(n))
      throw invalid_argument("Invalid TSP geometry");
    for (double v : xy)
      if (!(abs(v) < 1e50)) throw invalid_argument("Invalid coordinate");
    for (double v : hull)
      if (v != 0 && v != 1) throw invalid_argument("Invalid hull indicator");
    return;
  }
  const bool tw = problem == Problem::VRPTW;
  if (attributes.size() != (tw ? 4u : 1u) * n || !valid(capacity) || capacity == 0 ||
      demand(0) != 0)
    throw invalid_argument("Invalid capacity or customer attributes");
  for (int i = 0; i < n; ++i) {
    if (!valid(demand(i)) || demand(i) > capacity) throw invalid_argument("Invalid demand");
    if (tw && (!valid(ready(i)) || !valid(due(i)) || ready(i) > due(i) || !valid(service(i))))
      throw invalid_argument("Invalid time window or service");
  }
  if (tw) {
    tolerance = 1e-9 * max({1., *max_element(D.begin(), D.end()),
                            *max_element(attributes.begin() + 2 * n, attributes.begin() + 3 * n)});
    for (int i = 1; i < n; ++i) {
      double start = max(ready(i), ready(0) + service(0) + distance(0, i));
      if (start > due(i) + tolerance || start + service(i) + distance(i, 0) > due(0) + tolerance)
        throw invalid_argument("Infeasible single-customer route");
    }
  }
}

double Instance::scale() const {
  double sum = 0;
  for (int i = 0; i < n; ++i) {
    double near = numeric_limits<double>::infinity();
    for (int j = 0; j < n; ++j)
      if (i != j) near = min(near, distance(i, j));
    sum += near;
  }
  return sum ? sum / n : 1.;
}

// Never repair: validate the returned routes, independently of accumulated deltas.
Solution Instance::validate(Routes routes) const {
  vector<char> seen(n);
  double distance_sum = 0;
  if (problem == Problem::TSP && routes.size() != 1)
    throw invalid_argument("Expected a single tour");
  for (const auto &route : routes) {
    if (route.empty()) throw invalid_argument("Empty route");
    double load = 0, cost = 0, time = problem == Problem::VRPTW ? ready(0) : 0;
    int prev = 0;
    auto visit = [&](int i) {
      cost += distance(prev, i);
      if (problem == Problem::VRPTW) {
        time = max(ready(i), time + service(prev) + distance(prev, i));
        if (time > due(i) + tolerance) throw invalid_argument("Missed service window");
      }
      prev = i;
    };
    for (int i : route) {
      if (i <= 0 || i >= n || seen[i]) throw invalid_argument("Unexpected or duplicate customer");
      seen[i] = true;
      if (problem != Problem::TSP) load += demand(i);
      visit(i);
    }
    visit(0);
    if (load > capacity + 1e-9 * max(1., capacity)) throw invalid_argument("Capacity exceeded");
    distance_sum += cost;
  }
  if (find(seen.begin() + 1, seen.end(), 0) != seen.end())
    throw invalid_argument("Missing customer");
  return {std::move(routes), distance_sum};
}

Solution Rule::solve(const Instance &x) const {
  if (x.problem != problem) throw invalid_argument("Rule does not match the instance");
  const int n = x.n;
  Scorer score{tree.data(), probability};
  if (problem == Problem::TSP) {
    Route tour(n);
    tsp::Workspace work(n);
    auto solve = tsp_impact ? tsp::run<tsp::ImpactWidth> : tsp::run<tsp::Width>;
    solve(n, x.D.data(), x.xy.data(), x.hull.data(), score, tour.data(), work);
    return x.validate({Route(tour.begin() + 1, tour.end())});
  }
  vector<int> out(2 * n);
  if (problem == Problem::CVRP) {
    Workspace work(n);
    run<21>(n, x.D.data(), x.attributes.data(), x.capacity, score, out.data(), work);
  } else {
    tw::Workspace work(n);
    tw::run(n, x.D.data(), x.attributes.data(), x.capacity, score, out.data(), work, nullptr,
            x.tolerance);
  }
  // The last slot is reserved for the time-window fleet count.
  Routes routes;
  auto first = out.begin();
  for (auto it = first; it != out.end() - 1; ++it) {
    if (*it) continue;
    if (first == it) break;
    routes.emplace_back(first, it);
    first = it + 1;
  }
  return x.validate(std::move(routes));
}
} // namespace xco
