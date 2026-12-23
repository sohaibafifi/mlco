#pragma once

#include "workspace.hpp"
#include "score.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace xco {
struct Workspace : RouteWorkspace {
  Matrix<int> rank;
  std::vector<int> ids;
  explicit Workspace(int n) : RouteWorkspace(n), rank(n), ids(n) {}
};

// One greedy construction. See CVRPEmpty for the corresponding Python concepts.
template <int Features>
double run(int n, const double *D, const double *d, double Q, Scorer scorer, int *out,
           Workspace &work) {
  using namespace std;
  constexpr double infinity = numeric_limits<double>::infinity();
  const double limit = Q + 1e-9 * std::max(1., Q);
  work.reset(n);
  auto &routes = work.routes;
  auto &len = work.len;
  constexpr bool gs = Features >= 18;
  constexpr bool ranked = Features == 21;
  constexpr bool preferences = Features >= 20;
  auto &rank = work.rank;
  auto &S = work.savings;
  auto &G = work.generalized;
  auto &detour = work.detour;
  auto &delta = work.delta;
  double scale = 0;
  auto &placed = work.placed;
  auto &load = work.load;
  for (int i = 0; i < n; ++i) {
    double m = infinity;
    for (int j = 0; j < n; ++j) {
      if (j != i) {
        m = min(m, D[i * n + j]);
      }
      S[i][j] = D[i] + D[j] - D[i * n + j];
      if constexpr (gs) {
        detour[i][j] = D[i * n + j] - abs(D[i] - D[j]);
        G[i][j] = S[i][j] - 0.4 * detour[i][j];
      }
    }
    if constexpr (ranked) {
      int *ids = work.ids.data(), positive = 0;
      for (int j = 0; j < n; ++j) {
        rank[i][j] = 0;
        if (i && j && i != j && d[i] + d[j] <= limit && G[i][j] > 0) {
          ids[positive++] = j;
        }
      }
      sort(ids, ids + positive, [&](int x, int y) { return G[i][x] > G[i][y]; });
      int place = 0;
      for (int j = 0; j < positive; ++j) {
        if (!j || G[i][ids[j - 1]] > G[i][ids[j]]) {
          place = j + 1;
        }
        rank[i][ids[j]] = place;
      }
    }
    scale += m;
  }
  scale = scale > 0 ? scale / n : 1.;
  int nr = 0;
  double cost = 0;
  for (int z = 1; z < n; ++z) {
    auto &left = work.left;
    int m = 0;
    for (int k = 1; k < n; ++k) {
      if (!placed[k]) {
        left[m++] = k;
      }
    }
    auto &regret = work.regret;
    auto &favorite = work.favorite;
    if constexpr (preferences) {
      for (int ki = 0; ki < m; ++ki) {
        int k = left[ki], choice = 0;
        double best = 0, second = 0;
        for (int ji = 0; ji < m; ++ji) {
          int j = left[ji];
          if (j == k || d[k] + d[j] > limit) continue;
          double gain = G[k][j];
          if (gain > best) {
            second = best;
            best = gain;
            choice = j;
          } else {
            second = max(second, gain);
          }
        }
        regret[k] = (best - second) / scale;
        favorite[k] = best > second ? choice : 0;
      }
    }
    // First pass: per-customer best and second-best feasible routes.
    work.reset_step(n);
    auto &fit = work.fit, &pref = work.pref;
    auto &bestCost = work.bestCost, &lost = work.lost, &want = work.want;
    // Each route contributes len+1 edges. Store all edge costs in O(n^2).
    auto &offset = work.offset;
    for (int r = 0; r < nr; ++r) offset[r + 1] = offset[r] + len[r] + 1;
    for (int ki = 0; ki < m; ++ki) {
      int k = left[ki];
      double best = infinity, second = infinity;
      for (int r = 0; r <= nr; ++r) {
        if (load[r] + d[k] <= limit) {
          double temp = infinity;
          if (r < nr) {
            fit[k]++;
          }
          for (int e = 0; e <= len[r]; ++e) {
            if (e == 1 && len[r] == 1) {
              break;
            }
            int u = routes[r][e], v = routes[r][e + 1];
            double de = D[u * n + k] + D[k * n + v] - D[u * n + v];
            delta[k][offset[r] + e] = de;
            temp = min(temp, de);
          }
          if (temp < best) {
            second = best;
            best = temp;
            pref[k] = r;
          } else {
            second = min(second, temp);
          }
        }
      }
      bestCost[k] = best;
      lost[k] = (second < infinity) ? second - best : 0.;
      want[pref[k]] += d[k];
    }
    // Second pass: score each feasible insertion, updating a single winner.
    double maxscore = -infinity;
    int K = 0, R = 0, E = 0;
    for (int ki = 0; ki < m; ++ki) {
      int k = left[ki];
      double radius = D[k] / scale;
      double iso = infinity;

      for (int ji = 0; ji < m; ++ji) {
        if (left[ji] != k) {
          iso = min(iso, D[k * n + left[ji]]);
        }
      }
      if (iso == infinity) {
        iso = 0;
      }
      for (int r = 0; r <= nr; ++r) {
        double after = load[r] + d[k];
        if (after > limit) {
          continue;
        }
        int a = routes[r][1], b = routes[r][len[r]];
        double cont =
            (r == nr) ? 0 : min(10., (want[r] - (pref[k] == r ? d[k] : 0.)) / max(1., Q - after));
        double bef = 0, fa = 0, fb = 0, fk = 0, opp = 0;
        double partner = 0;
        int fits = 0, blocked = 0;
        for (int ji = 0; ji < m; ++ji) {
          int j = left[ji];
          if constexpr (preferences) {
            if (favorite[j] == k && after + d[j] > limit) ++blocked;
          }
          if (j == k || load[r] + d[j] > limit) {
            continue;
          }
          bef = max(bef, max(S[a][j], S[b][j]));
          if (r < nr && pref[j] == r && after + d[j] > limit) {
            opp = max(opp, lost[j]);
          }
          if (after + d[j] <= limit) {
            fits++;
            fa = max(fa, S[a][j]);
            fb = max(fb, S[b][j]);
            fk = max(fk, S[k][j]);
            if constexpr (gs) {
              partner = max(partner, G[k][j]);
            }
          }
        }
        for (int e = 0; e <= len[r]; ++e) {
          if (e == 1 && len[r] == 1) {
            break;
          }
          double de = delta[k][offset[r] + e] / scale;
          double pot = (e == 0 ? max(fk, fb) : e == len[r] ? max(fa, fk) : max(fa, fb)) - bef;
          int u = routes[r][e], v = routes[r][e + 1];
          // Delay the O(remaining customers) flexibility count until a predicate
          // needs it, or this candidate can still tie the best action.
          auto flexibility = [&]() {
            int flex = 0;
            for (int ji = 0; ji < m; ++ji) {
              int j = left[ji];
              if (j == k || after + d[j] > limit) {
                continue;
              }
              double next = min(D[u * n + j] + D[j * n + k] - D[u * n + k],
                                D[k * n + j] + D[j * n + v] - D[k * n + v]);
              if (next < bestCost[j] - 1e-9 * scale) {
                ++flex;
              }
            }
            return double(flex) / max(1, m - 1);
          };
          // Features follow CONCEPTS. Internal rows: feature, cut, left, right.
          // Leaf rows: -1, Features raw slopes, intercept.

          double x[Features] = {de,
                                radius,
                                after / Q,
                                double(min(fit[k], 10)),
                                cont,
                                pot / scale,
                                min(D[u * n + k], D[k * n + v]) / scale,
                                D[u * n + v] / scale,
                                d[k] / Q,
                                iso / scale,
                                lost[k] / scale,
                                double(r == nr),
                                opp / scale,
                                fits ? -1. : 0., // -1 marks an unevaluated flexibility
                                fits == 0 && m > 1 ? max(0., Q - after) / Q : 0.};
          if constexpr (gs) {
            double link = max(0., max(G[u][k], G[k][v]));
            x[15] = (detour[u][k] + detour[k][v] - detour[u][v]) / scale;
            x[16] = max(0., G[u][v] - link) / scale;
            x[17] = max(0., partner - link) / scale;
          }
          if constexpr (ranked) {
            auto mutual = [&](int j) { return rank[k][j] ? 2. / (rank[k][j] + rank[j][k]) : 0.; };
            x[18] = max(mutual(u), mutual(v));
          }
          if constexpr (preferences) {
            x[Features - 2] = regret[k];
            x[Features - 1] = blocked;
          }
          const double *node;
          double score = scorer(x, maxscore, flexibility, node);
          // XCOPolicy breaks ties by farthest insertion, then by the last
          // action index (openings are listed after existing routes).
          bool wins = score > maxscore;
          if (score == maxscore && K != 0) {
            auto secondary = [&](int customer, int route, int edge) {
              double near = D[customer];
              for (int j = 1; j < n; ++j) {
                if (placed[j]) {
                  near = min(near, D[customer * n + j]);
                }
              }
              return (near / scale) * 1e6 - delta[customer][offset[route] + edge] / scale;
            };
            double candidate = secondary(k, r, e), incumbent = secondary(K, R, E);
            wins = candidate > incumbent || (candidate == incumbent && (r == nr || R < nr));
          }
          if (wins) {
            maxscore = score;
            K = k;
            R = r;
            E = e;
          }
        }
      }
    }
    if (!K || !isfinite(maxscore)) throw std::overflow_error("Nonfinite insertion score");
    cost += delta[K][offset[R] + E];
    load[R] += d[K];
    placed[K] = true;
    if (R == nr) {
      nr++;
    }
    for (int j = len[R]; j > E; --j) {
      routes[R][j + 1] = routes[R][j];
    }
    routes[R][E + 1] = K;
    routes[R][len[R] + 2] = 0;
    len[R]++;
  }
  int c = 0;
  for (int r = 0; r < nr; r++) {
    for (int e = 1; e <= len[r]; e++) {
      out[c++] = routes[r][e];
    }
    out[c++] = 0;
  }
  if (!isfinite(cost)) throw std::overflow_error("Nonfinite route cost");
  return cost;
}

} // namespace xco
