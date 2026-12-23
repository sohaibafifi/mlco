#pragma once

#include "workspace.hpp"
#include "score.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace xco::tsp {
struct Workspace {
  Matrix<int> crossing;
  Matrix<double> delta;
  std::vector<int> order, rank;
  std::vector<char> used;
  std::vector<int> preferred;
  std::vector<double> runner_up, damage;
  explicit Workspace(int n)
      : crossing(n), delta(n), order(n), rank(n), used(n), preferred(n), runner_up(n), damage(n) {}
};
constexpr int Width = 12;
constexpr int ImpactWidth = Width + 2;

// Score the same (unvisited city, cycle edge) pairs as TSPInsertion.
// A crossing count changes only on the edge removed and the two edges inserted.
template <int Features>
inline double run(int n, const double *D, const double *xy, const double *hull, Scorer scorer,
                  int *tour, Workspace &work) {
  using namespace std;
  auto dist = [&](int a, int b) { return D[a * n + b]; };
  auto side = [&](int a, int b, int c) {
    const double *p = xy + 2 * a, *q = xy + 2 * b, *r = xy + 2 * c;
    return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
  };
  auto crosses = [&](int a, int b, int c, int d) {
    return side(a, b, c) * side(a, b, d) < 0 && side(c, d, a) * side(c, d, b) < 0;
  };
  constexpr double inf = numeric_limits<double>::infinity();
  double scale = 0;
  for (int i = 0; i < n; ++i) {
    double nearest = inf;
    for (int j = 0; j < n; ++j)
      if (j != i) nearest = min(nearest, dist(i, j));
    scale += nearest;
  }
  scale = scale > 0 ? scale / n : 1.;
  tour[0] = 0;
  tour[1] = int(max_element(D + 1, D + n) - D);
  auto &used = work.used;
  fill(used.begin(), used.end(), 0);
  used[0] = used[tour[1]] = true;
  auto &crossing = work.crossing;
  crossing.clear();
  auto &delta = work.delta;
  for (int m = 2; m < n; ++m) {
    double smallest = inf;
    for (int k = 1; k < n; ++k) {
      if (used[k]) continue;
      double cheapest = inf;
      if constexpr (Features == ImpactWidth) work.runner_up[k] = inf;
      for (int e = 0; e < m; ++e) {
        int a = tour[e], b = tour[(e + 1) % m];
        delta[k][e] = dist(a, k) + dist(k, b) - dist(a, b);
        smallest = min(smallest, delta[k][e]);
        if constexpr (Features == ImpactWidth) {
          double cost = delta[k][e];
          if (cost < cheapest) {
            work.preferred[k] = e;
            work.runner_up[k] = cheapest;
            cheapest = cost;
          } else {
            work.runner_up[k] = min(work.runner_up[k], cost);
          }
        }
      }
    }
    int city = -1, edge = -1;
    double best = -inf, tie = -inf;
    for (int k = 1; k < n; ++k) {
      if (used[k]) continue;
      int *order = work.order.data(), *rank = work.rank.data();
      iota(order, order + m, 0);
      sort(order, order + m, [&](int a, int b) {
        return delta[k][a] < delta[k][b] || (delta[k][a] == delta[k][b] && a < b);
      });
      double near = inf, iso = inf;
      for (int i = 0; i < m; ++i) {
        rank[order[i]] = min(i, 10);
        near = min(near, dist(k, tour[i]));
      }
      for (int j = 1; j < n; ++j)
        if (!used[j] && j != k) iso = min(iso, dist(k, j));
      if (iso == inf) iso = 0;
      if constexpr (Features == ImpactWidth) {
        // Only a city losing its cheapest edge can be displaced. Its next
        // option is either the runner-up or one of the two proposed edges.
        fill_n(work.damage.begin(), m, 0.);
        for (int j = 1; j < n; ++j) {
          if (used[j] || j == k) continue;
          int e = work.preferred[j], a = tour[e], b = tour[(e + 1) % m];
          double alternate = min({work.runner_up[j], dist(a, j) + dist(j, k) - dist(a, k),
                                  dist(k, j) + dist(j, b) - dist(k, b)});
          work.damage[e] = max(work.damage[e], alternate - delta[j][e]);
        }
      }
      const double first = delta[k][order[0]], regret = delta[k][order[1]] - first;
      for (int e = 0; e < (m == 2 ? 1 : m); ++e) {
        int a = tour[e], b = tour[(e + 1) % m];
        double de = delta[k][e];
        double x[Features] = {de / scale,
                              (de - smallest) / scale,
                              double(rank[e]),
                              (de - first) / scale,
                              regret / scale,
                              near / scale,
                              iso / scale,
                              dist(a, b) / scale,
                              min(dist(k, a), dist(k, b)) / scale,
                              double(min(10, crossing[k][a] + crossing[k][b])),
                              hull[k],
                              double(m) / n};
        if constexpr (Features == ImpactWidth) {
          double leg = min(dist(k, a), dist(k, b));
          x[12] = leg > 0 ? de / leg : 0.;
          x[13] = work.damage[e] / scale;
        }
        const double *node;
        double score = scorer(x, best, [] { return 0.; }, node);
        double secondary = x[5] * 1e6 - x[0];
        if (score > best || (score == best && secondary >= tie)) {
          best = score;
          tie = secondary;
          city = k;
          edge = e;
        }
      }
    }
    int a = tour[edge], b = tour[(edge + 1) % m];
    used[city] = true;
    for (int k = 1; k < n; ++k) {
      if (used[k]) continue;
      for (int e = 0; e < m; ++e) {
        int u = tour[e];
        crossing[k][u] += crosses(k, u, a, city) + crosses(k, u, city, b) - crosses(k, u, a, b);
        if (e != edge) crossing[k][city] += crosses(k, city, u, tour[(e + 1) % m]);
      }
    }
    move_backward(tour + edge + 1, tour + m, tour + m + 1);
    tour[edge + 1] = city;
  }
  double cost = 0;
  for (int i = 0; i < n; ++i) cost += dist(tour[i], tour[(i + 1) % n]);
  if (!isfinite(cost)) throw overflow_error("Nonfinite tour cost");
  return cost;
}
} // namespace xco::tsp
