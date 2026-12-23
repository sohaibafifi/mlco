#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace xco {
// Distance offsets in the kernels are products of two int indices.
inline bool indexable(std::size_t n) {
  return n >= 2 && n <= std::size_t(std::numeric_limits<int>::max()) / n;
}

template <class T> class Matrix {
  std::size_t stride;
  std::vector<T> data;

public:
  explicit Matrix(int n, int cols = 0) : stride(cols ? cols : n), data(n * stride) {}
  T *operator[](int i) { return data.data() + i * stride; }
  void clear() { std::fill(data.begin(), data.end(), T{}); }
};

// One allocation per buffer per worker, reused across all cases in the batch.
// A route includes its two implicit depots. There are fewer than 2*n edges.
struct RouteWorkspace {
  Matrix<int> routes;
  Matrix<double> savings, generalized, detour, delta;
  std::vector<int> len, left, favorite, fit, pref, offset;
  std::vector<char> placed;
  std::vector<double> load, regret, bestCost, lost, want;

  explicit RouteWorkspace(int n)
      : routes(n, n + 1), savings(n), generalized(n), detour(n), delta(n, 2 * n), len(n), left(n),
        favorite(n), fit(n), pref(n), offset(n), placed(n), load(n), regret(n), bestCost(n),
        lost(n), want(n) {}

  void reset(int n) {
    std::fill_n(len.data(), n, 0);
    std::fill_n(placed.data(), n, 0);
    std::fill_n(load.data(), n, 0.);
    for (int i = 0; i < n; ++i) routes[i][0] = routes[i][1] = 0;
  }
  void reset_step(int n) {
    std::fill_n(fit.data(), n, 0);
    std::fill_n(pref.data(), n, 0);
    std::fill_n(want.data(), n, 0.);
  }
};
} // namespace xco
