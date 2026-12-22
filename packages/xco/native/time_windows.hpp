#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace xco::tw {
constexpr int max_customers = 200;
// Depot and a spare slot for the closing edge of a full-length route.
constexpr int N = max_customers + 2;

struct Workspace {
  int routes[N][N];
  double early[N][N], late[N][N], restwait[N][N];
  double savings[N][N], generalized[N][N], detour[N][N], delta[N][2 * N];
};

// One parallel, empty-start construction. The final row is the depot self-loop.
constexpr int Features = 39;
constexpr int Trace = Features + 5;
double run(int n, const double *D, const double *d, double Q, const double *tree, int *out,
           Workspace &work, double *audit) {
  const double *ready = d + n, *due = ready + n, *service = due + n;
  const double H = due[0], tol = 1e-9 * H;
  auto &early = work.early;
  auto &late = work.late;
  auto &restwait = work.restwait;
  auto &routes = work.routes;
  for (int i = 0; i < n; ++i) {
    routes[i][0] = routes[i][1] = 0;
    early[i][0] = ready[0];
    early[i][1] = restwait[i][1] = 0.;
  }
  int changed = -1;
  using namespace std;
  constexpr double infinity = numeric_limits<double>::infinity();
  int len[N] = {};
  auto &S = work.savings;
  auto &G = work.generalized;
  auto &detour = work.detour;
  auto &delta = work.delta;
  double scale = 0;
  bool placed[N] = {};
  double load[N] = {};
  for (int i = 0; i < n; ++i) {
    double m = infinity;
    for (int j = 0; j < n; ++j) {
      if (j != i) {
        m = min(m, D[i * n + j]);
      }
      S[i][j] = D[i] + D[j] - D[i * n + j];
      detour[i][j] = D[i * n + j] - abs(D[i] - D[j]);
      G[i][j] = S[i][j] - 0.4 * detour[i][j];
    }

    scale += m;
  }
  scale = scale > 0 ? scale / n : 1.;
  // External impact: signed mean of the larger order margin, as in eq. 2.7.
  // Incompatibility also accounts for service, depot reachability and return.
  double ext[N] = {};
  int incompatible[N] = {};
  auto pairMargin = [&](int i, int j) {
    return max(due[j] - ready[i], due[i] - ready[j]) - D[i * n + j];
  };
  auto canOrder = [&](int i, int j) {
    double ti = max(ready[i], ready[0] + service[0] + D[i]);
    double tj = max(ready[j], ti + service[i] + D[i * n + j]);
    return ti <= due[i] + tol && tj <= due[j] + tol && tj + service[j] + D[j * n] <= H + tol;
  };
  auto conflict = [&](int i, int j) { return !canOrder(i, j) && !canOrder(j, i); };
  for (int i = 1; i < n; ++i)
    for (int j = 1; j < n; ++j)
      if (i != j) {
        ext[i] += pairMargin(i, j);
        incompatible[i] += conflict(i, j);
      }
  int nr = 0;
  double cost = 0;
  for (int z = 1; z < n; ++z) {
    int left[N], m = 0;
    for (int k = 1; k < n; ++k) {
      if (!placed[k]) {
        left[m++] = k;
      }
    }
    double regret[N];
    int favorite[N];
    for (int ki = 0; ki < m; ++ki) {
      int k = left[ki], choice = 0;
      double best = 0, second = 0;
      for (int ji = 0; ji < m; ++ji) {
        int j = left[ji];
        if (j == k || d[k] + d[j] > Q) continue;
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
    // Cache earliest starts, latest starts, and downstream waiting at each affected route.
    if (changed >= 0) {
      int r = changed;
      for (int e = 0; e <= len[r]; ++e) {
        int u = routes[r][e], v = routes[r][e + 1];
        early[r][e + 1] = max(ready[v], early[r][e] + service[u] + D[u * n + v]);
      }
      late[r][len[r] + 1] = H;
      restwait[r][len[r] + 1] = 0.;
      for (int e = len[r]; e >= 0; --e) {
        int u = routes[r][e], v = routes[r][e + 1];
        late[r][e] = min(due[u], late[r][e + 1] - D[u * n + v] - service[u]);
        restwait[r][e] =
            restwait[r][e + 1] + max(0., early[r][e + 1] - early[r][e] - service[u] - D[u * n + v]);
      }
    }
    late[nr][1] = H;
    int options[N] = {};
    double sumDe[N] = {}, sumPush[N] = {}, reg[N] = {};
    // First pass: per-customer best and second-best feasible routes.
    int fit[N] = {}, pref[N] = {};
    double bestCost[N] = {}, lost[N] = {}, want[N] = {};
    // Each route contributes len+1 edges. Store all edge costs in O(n^2).
    int offset[N] = {};
    for (int r = 0; r < nr; ++r) offset[r + 1] = offset[r] + len[r] + 1;
    for (int ki = 0; ki < m; ++ki) {
      int k = left[ki];
      double best = infinity, second = infinity;
      double firstTW = infinity, secondTW = infinity;
      for (int r = 0; r <= nr; ++r) {
        if (load[r] + d[k] <= Q) {
          double temp = infinity;

          for (int e = 0; e <= len[r]; ++e) {
            int u = routes[r][e], v = routes[r][e + 1];
            double start = max(early[r][e] + service[u] + D[u * n + k], ready[k]);
            if (start > due[k] + tol || start + service[k] + D[k * n + v] > late[r][e + 1] + tol) {
              delta[k][offset[r] + e] = infinity;
              continue;
            }
            if (r < nr) ++options[k];
            double de = D[u * n + k] + D[k * n + v] - D[u * n + v];
            delta[k][offset[r] + e] = de;
            temp = min(temp, de);
            if (r < nr) {
              double shift = max(0., start + service[k] + D[k * n + v] - early[r][e + 1]);
              sumDe[k] += de;
              sumPush[k] += shift;
              double tw = de + shift;
              if (tw < firstTW) {
                secondTW = firstTW;
                firstTW = tw;
              } else
                secondTW = min(secondTW, tw);
            }
          }
          if (r < nr && temp < infinity) ++fit[k];
          if (temp < best) {
            second = best;
            best = temp;
            pref[k] = r;
          } else {
            second = min(second, temp);
          }
        }
      }
      reg[k] = options[k] > 1 ? log1p((secondTW - firstTW) / scale) : 0.;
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
      double extAvg = m > 1 ? ext[k] / ((m - 1) * H) : 0.;
      double bad = m > 1 ? double(incompatible[k]) / (m - 1) : 0.;
      double meanDe = options[k] ? log1p(sumDe[k] / (options[k] * scale)) : 0.;
      double meanPush = options[k] ? log1p(sumPush[k] / (options[k] * scale)) : 0.;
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
        // Only now suppress the depot self-loop. Regret still compares it.
        if (r == nr && options[k]) continue;
        double after = load[r] + d[k];
        if (after > Q) {
          continue;
        }
        bool usable = false;
        for (int e = 0; e <= len[r]; ++e)
          if (delta[k][offset[r] + e] != infinity) {
            usable = true;
            break;
          }
        if (!usable) continue;
        int a = routes[r][1], b = routes[r][len[r]];
        double cont =
            (r == nr) ? 0 : min(10., (want[r] - (pref[k] == r ? d[k] : 0.)) / max(1., Q - after));
        double bef = 0, fa = 0, fb = 0, fk = 0, opp = 0;
        double partner = 0;
        int fits = 0, blocked = 0;
        for (int ji = 0; ji < m; ++ji) {
          int j = left[ji];
          if (favorite[j] == k && after + d[j] > Q) ++blocked;
          if (j == k || load[r] + d[j] > Q) {
            continue;
          }
          bef = max(bef, max(S[a][j], S[b][j]));
          if (r < nr && pref[j] == r && after + d[j] > Q) {
            opp = max(opp, lost[j]);
          }
          if (after + d[j] <= Q) {
            fits++;
            fa = max(fa, S[a][j]);
            fb = max(fb, S[b][j]);
            fk = max(fk, S[k][j]);
            partner = max(partner, G[k][j]);
          }
        }
        for (int e = 0; e <= len[r]; ++e) {
          if (!isfinite(delta[k][offset[r] + e])) continue;
          double de = delta[k][offset[r] + e] / scale;
          double pot = (e == 0 ? max(fk, fb) : e == len[r] ? max(fa, fk) : max(fa, fb)) - bef;
          int u = routes[r][e], v = routes[r][e + 1];
          // Delay the O(remaining customers) flexibility count until a predicate
          // needs it, or this candidate can still tie the best action.
          auto flexibility = [&]() {
            int flex = 0;
            for (int ji = 0; ji < m; ++ji) {
              int j = left[ji];
              if (j == k || after + d[j] > Q) {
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
                                fits ? -1. : 0.,  // -1 marks an unevaluated flexibility
                                fits == 0 && m > 1 ? (Q - after) / Q : 0.};
          double link = max(0., max(G[u][k], G[k][v]));
          x[15] = (detour[u][k] + detour[k][v] - detour[u][v]) / scale;
          x[16] = max(0., G[u][v] - link) / scale;
          x[17] = max(0., partner - link) / scale;

          x[18] = regret[k];
          x[19] = blocked;
          // Time attributes of a feasible k in u -> v. All times are scale-free.
          double arrival = early[r][e] + service[u] + D[u * n + k];
          double start = max(arrival, ready[k]);
          double next = max(ready[v], start + service[k] + D[k * n + v]);
          double push = max(0., next - early[r][e + 1]);
          double available = max(0., late[r][e + 1] - early[r][e + 1]);
          double margin = max(0., min(due[k] - start, late[r][e + 1] - next));
          x[20] = ready[k] / H;
          x[21] = due[k] / H;
          x[22] = log1p((due[k] - ready[k]) / scale);
          x[23] = log1p((start - arrival) / scale);
          x[24] = log1p(push / scale);
          x[25] = log1p(margin / scale);
          x[26] = push / (scale + available);
          x[27] = log1p(max(0., push - restwait[r][e + 1]) / scale);
          x[28] = log1p(options[k]);
          x[29] = log1p(max(0., due[k] - start) / scale);
          x[30] = log1p(max(0., available - push) / scale);
          x[31] = (e == len[r] ? (e == 0 ? 0. : 1.) : 0.);
          x[32] = log1p((start - ready[k]) / scale);
          x[33] = extAvg;
          x[34] = bad;
          x[35] = meanDe;
          x[36] = meanPush;
          x[37] = reg[k];
          // Reduction of the predecessor's latest permissible departure, accounting
          // for both the new customer's deadline and all downstream windows.
          double before = min(due[u], late[r][e + 1] - service[u] - D[u * n + v]);
          double lastK = min(due[k], late[r][e + 1] - service[k] - D[k * n + v]);
          double afterK = min(due[u], lastK - service[u] - D[u * n + k]);
          x[38] = log1p(max(0., before - afterK) / scale);
          const double *node = tree;
          while (node[0] >= 0) {
            int feature = int(node[0]);
            if (feature == 13 && x[13] < 0) {
              x[13] = flexibility();
            }
            node = tree + (Features + 2) * int(node[2 + (float(x[feature]) > node[1])]);
          }
          const double *t = node + 1;
          double score = t[Features];
          for (int c = 0; c < 13; ++c) {
            score += t[c] * x[c];
          }
          if (x[13] < 0) {
            // Its value is in [0,1]. Preserve summation order for the bound
            // and keep ties for the normal deterministic tie-breaking below.
            double upper = score + max(0., t[13]);
            for (int c = 14; c < Features; ++c) {
              upper += t[c] * x[c];
            }
            if (upper < maxscore) {
              continue;
            }
            x[13] = t[13] ? flexibility() : 0.;
          }
          for (int c = 13; c < Features; ++c) {
            score += t[c] * x[c];
          }
          if (!isfinite(score)) throw std::overflow_error("Nonfinite insertion score");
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
            if (audit) {
              double *p = audit + (z - 1) * Trace;
              if (!t[13] && fits) x[13] = flexibility();
              copy(x, x + 39, p);
              p[39] = double((node - tree) / 41);
              p[40] = k;
              p[41] = r;
              p[42] = e;
              p[43] = score;
            }
            maxscore = score;
            K = k;
            R = r;
            E = e;
          }
        }
      }
    }
    if (!K || !isfinite(maxscore)) throw std::overflow_error("Nonfinite insertion score");
    for (int ki = 0; ki < m; ++ki) {
      int j = left[ki];
      if (j != K) {
        ext[j] -= pairMargin(j, K);
        incompatible[j] -= conflict(j, K);
      }
    }
    changed = R;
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
  out[2 * n - 1] = nr;
  return cost;
}

}  // namespace xco::tw
