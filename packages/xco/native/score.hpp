#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace xco {
// Internal rows: feature, cut, left, right. Leaves: -1, raw slopes, intercept.
// Training uses logits. Probability rules also need the secondary tie-breaker
// when the sigmoid rounds distinct logits to the same value.
struct Scorer {
  const double *tree;
  bool probability = false;

  template <int Width, class Flex>
  double operator()(double (&x)[Width], double best, Flex flexibility, const double *&node) const {
    node = tree;
    while (node[0] >= 0) {
      int feature = int(node[0]);
      if constexpr (Width >= 15) {
        if (feature == 13 && x[13] < 0) x[13] = flexibility();
      }
      node = tree + (Width + 2) * int(node[2 + (float(x[feature]) > node[1])]);
    }
    const double *t = node + 1;
    double score = t[Width];
    for (int c = 0; c < Width; ++c) {
      if constexpr (Width >= 15) {
        if (c == 13 && x[13] < 0) {
          // Flexibility is in [0,1]. Preserve summation order for the bound,
          // and keep ties for the normal deterministic tie-breaking below.
          double upper = score + std::max(0., t[13]);
          for (int j = 14; j < Width; ++j) upper += t[j] * x[j];
          if (!probability && upper < best) return upper;
          x[13] = t[13] ? flexibility() : 0.;
        }
      }
      score += t[c] * x[c];
    }
    if (!std::isfinite(score)) throw std::overflow_error("Nonfinite insertion score");
    return probability ? 1. / (1. + std::exp(-score)) : score;
  }
};
} // namespace xco
