#include "inference.hpp"
#include "workspace.hpp"
#include <numeric>
#include <tuple>

namespace xco {
namespace {
using namespace std;
constexpr double inf = numeric_limits<double>::infinity();

// Both controls order singleton pairs once. Only two route ends can participate
// in a later merge. Keep creation order and orientation for exact route replay.
Routes savings(const Instance &x, bool generalized) {
  struct Pair {
    double score, saving;
    int i, j;
  };
  vector<Pair> links;
  const int n = x.n;
  // Keep the historical normalization. Evaluate the three terms explicitly
  // rather than depending on the host BLAS's reduction/FMA order.
  double scale = 2 * (accumulate(x.D.begin(), x.D.end(), 0.) / x.D.size());
  if (!scale) scale = 1.;
  for (int i = 1; i < n; ++i)
    for (int j = i + 1; j < n; ++j) {
      if (x.demand(i) + x.demand(j) > x.capacity + 1e-9 * max(1., x.capacity)) continue;
      double a = x.D[i] / scale, b = x.D[j] / scale, d = x.distance(i, j) / scale;
      double saving = a + b - d;
      links.push_back({generalized ? saving - 0.4 * d + 0.4 * abs(a - b) : saving, saving, i, j});
    }
  sort(links.begin(), links.end(), [](const Pair &a, const Pair &b) {
    return tie(a.score, a.saving, a.i, a.j) > tie(b.score, b.saving, b.i, b.j);
  });
  Routes routes(n);
  vector<int> owner(n);
  vector<double> load = x.attributes;
  for (int i = 1; i < n; ++i) {
    routes[i] = {i};
    owner[i] = i;
  }
  for (const auto &link : links) {
    int i = link.i, j = link.j;
    int a = owner[i], b = owner[j];
    if (!a || !b || a == b || load[a] + load[b] > x.capacity + 1e-9) continue;
    auto &left = routes[a], &right = routes[b];
    if (left.back() != i) reverse(left.begin(), left.end());
    if (right.front() != j) reverse(right.begin(), right.end());
    owner[i] = owner[j] = 0;
    owner[left.front()] = owner[right.back()] = int(routes.size());
    left.insert(left.end(), right.begin(), right.end());
    right.clear();
    Route merged = std::move(left);
    routes.push_back(std::move(merged));
    load.push_back(load[a] + load[b]);
  }
  routes.erase(remove_if(routes.begin(), routes.end(), [](auto &r) { return r.empty(); }),
               routes.end());
  return routes;
}

int farthest(const Instance &x) {
  return int(max_element(x.D.begin() + 1, x.D.begin() + x.n) - x.D.begin());
}

Routes tsp_insertion(const Instance &x, bool regret) {
  Route tour{0, farthest(x)};
  vector<char> used(x.n);
  used[0] = used[tour[1]] = true;
  double scale = x.scale();
  for (int m = 2; m < x.n; ++m) {
    int city = -1, edge = -1;
    pair<double, double> best{-inf, -inf};
    for (int k = 1; k < x.n; ++k)
      if (!used[k]) {
        double near = inf, first = inf, second = inf;
        int position = 0;
        for (int e = 0; e < m; ++e) {
          int a = tour[e], b = tour[(e + 1) % m];
          double delta = x.distance(a, k) + x.distance(k, b) - x.distance(a, b);
          near = min(near, x.distance(a, k));
          if (delta < first) {
            second = first;
            first = delta;
            position = e;
          } else {
            second = min(second, delta);
            if (regret && delta == first && m > 2) position = e;
          }
        }
        // Farthest picks the first city and edge on ties. Regret picks the
        // last action after comparing the secondary baseline score.
        auto key = regret ? make_pair((second - first) / scale, near / scale * 1e6 - first / scale)
                          : make_pair(near, 0.);
        if (key > best || (regret && key == best)) {
          city = k;
          edge = position;
          best = key;
        }
      }
    tour.insert(tour.begin() + edge + 1, city);
    used[city] = true;
  }
  return {Route(tour.begin() + 1, tour.end())};
}

// Parallel regret-3 seeds a greedy incompatibility clique and adds customers
// farthest from that set until the capacity lower bound is reached.
Route seeds(const Instance &x) {
  auto can_order = [&](int i, int j) {
    double first = max(x.ready(i), x.D[i]);
    double next = max(first + x.service(i) + x.distance(i, j), x.ready(j));
    return next <= x.due(j) + 1e-8 && next + x.service(j) + x.D[j] <= x.due(0) + 1e-8 &&
           x.demand(i) + x.demand(j) <= x.capacity;
  };
  Matrix<char> conflict(x.n);
  for (int i = 1; i < x.n; ++i)
    for (int j = 1; j < i; ++j)
      conflict[i][j] = conflict[j][i] = !can_order(i, j) && !can_order(j, i);
  Route selected, left(x.n - 1);
  iota(left.begin(), left.end(), 1);
  while (!left.empty()) {
    int city = 0;
    pair<int, double> best{-1, 0};
    for (int i : left) {
      int count = 0;
      for (int j : left) count += conflict[i][j];
      auto key = make_pair(count, x.D[i]);
      if (key > best) {
        best = key;
        city = i;
      }
    }
    selected.push_back(city);
    left.erase(remove_if(left.begin(), left.end(), [&](int j) { return !conflict[city][j]; }),
               left.end());
  }
  double total = accumulate(x.attributes.begin(), x.attributes.begin() + x.n, 0.);
  int lower = min(x.n - 1, int(ceil(total / x.capacity)));
  vector<char> used(x.n);
  for (int i : selected) used[i] = true;
  while (int(selected.size()) < lower) {
    int city = 0;
    pair<double, double> best{-1, 0};
    for (int i = 1; i < x.n; ++i)
      if (!used[i]) {
        double near = inf;
        for (int j : selected) near = min(near, x.distance(i, j));
        auto key = make_pair(near, x.D[i]);
        if (key > best) {
          best = key;
          city = i;
        }
      }
    selected.push_back(city);
    used[city] = true;
  }
  return selected;
}

struct Trip {
  Route nodes{0, 0};
  vector<double> start, slack;
  double load = 0;

  // Rebuild only the modified route. Slack includes downstream waiting.
  void insert(const Instance &x, int k, int e) {
    nodes.insert(nodes.begin() + e + 1, k);
    load += x.demand(k);
    if (x.problem != Problem::VRPTW) return;
    int m = int(nodes.size()) - 1;
    start.resize(m + 1);
    slack.resize(m + 1);
    start[0] = x.ready(0);
    for (int i = 0; i < m; ++i) {
      int u = nodes[i], v = nodes[i + 1];
      start[i + 1] = max(x.ready(v), start[i] + x.service(u) + x.distance(u, v));
    }
    slack[m] = x.due(0) - start[m];
    for (int i = m - 1; i > 0; --i) {
      int u = nodes[i], v = nodes[i + 1];
      double wait = start[i + 1] - (start[i] + x.service(u) + x.distance(u, v));
      slack[i] = min(x.due(u) - start[i], wait + slack[i + 1]);
    }
  }
  bool feasible(const Instance &x, int k, int e) const {
    if (x.problem != Problem::VRPTW) return true;
    int u = nodes[e], v = nodes[e + 1];
    double t = max(start[e] + x.service(u) + x.distance(u, k), x.ready(k));
    double push = max(t + x.service(k) + x.distance(k, v), x.ready(v)) - start[e + 1];
    return t <= x.due(k) + x.tolerance && push <= slack[e + 1] + x.tolerance;
  }
};

enum class Method { Farthest, Regret, Regret3 };
struct Move {
  int k, r, e;
};

Routes vehicle_insertion(const Instance &x, Method method, int limit) {
  const bool tw = x.problem == Problem::VRPTW, parallel = method == Method::Regret3;
  const bool regret = method == Method::Regret;
  const double scale = x.scale(), capacity = x.capacity + 1e-9 * max(1., x.capacity);
  int n = x.n - 1;
  double penalty = (double(n) + (limit ? limit : n)) * *max_element(x.D.begin(), x.D.end()) + 1;
  vector<Trip> trips;
  vector<char> placed(x.n);
  auto apply = [&](Move move) {
    if (move.r == int(trips.size())) trips.emplace_back();
    trips[move.r].insert(x, move.k, move.e);
    placed[move.k] = true;
  };
  Route initial;
  if (parallel)
    initial = seeds(x);
  else if (tw)
    initial = {farthest(x)}; // the classical TW controls start with one seed
  for (int i : initial) apply({i, int(trips.size()), 0});
  for (int step = int(initial.size()); step < n; ++step) {
    int nr = int(trips.size());
    Move winner{};
    tuple<double, double, int, int, int, int> best{-inf, -inf, 0, 0, 0, 0};
    for (int k = 1; k < x.n; ++k)
      if (!placed[k]) {
        double near = x.D[k];
        for (int j = 1; j < x.n; ++j)
          if (placed[j]) near = min(near, x.distance(k, j));
        // Best three route costs, not the best three positions. A parallel
        // opening is the fallback for each missing alternative.
        double open = 2 * x.D[k] + (parallel ? penalty : 0.);
        double first = inf, second = inf, third = inf;
        Move candidate{};
        for (int r = 0; r <= nr; ++r) {
          double cost = open;
          int pos = 0;
          if (r < nr) {
            auto &trip = trips[r];
            if (trip.load + x.demand(k) > capacity) continue;
            cost = inf;
            int edges = int(trip.nodes.size()) - 1;
            if (!tw && edges == 2) edges = 1;
            for (int e = 0; e < edges; ++e) {
              if (!trip.feasible(x, k, e)) continue;
              int u = trip.nodes[e], v = trip.nodes[e + 1];
              double delta = x.distance(u, k) + x.distance(k, v) - x.distance(u, v);
              if (delta < cost || (regret && delta == cost)) {
                cost = delta;
                pos = e;
              }
            }
            if (cost == inf) continue;
          }
          if (cost < first || (regret && cost == first)) {
            third = second;
            second = first;
            first = cost;
            candidate = {k, r, pos};
          } else if (cost < second) {
            third = second;
            second = cost;
          } else
            third = min(third, cost);
        }
        // Openings are listed after existing positions. Farthest uses argmax
        // (first); ordinary regret uses lexicographic ranks (last).
        double primary = regret && second < inf ? (second - first) / scale : 0.;
        double secondary = near / scale * 1e6 - first / scale;
        int sign = regret ? 1 : -1;
        if (parallel) {
          primary = (min(second, open) - first) + (min(third, open) - first);
          secondary = primary > 0 ? -first : x.D[k];
        }
        auto key = make_tuple(primary, secondary, parallel ? 0 : sign * (candidate.r == nr),
                              sign * k, sign * candidate.r, sign * candidate.e);
        if (key > best) {
          best = key;
          winner = candidate;
        }
      }
    apply(winner);
  }
  Routes routes;
  for (auto &trip : trips) routes.emplace_back(trip.nodes.begin() + 1, trip.nodes.end() - 1);
  return routes;
}
} // namespace

Solution Instance::baseline(const std::string &name, int limit) const {
  if (limit < 0) throw std::invalid_argument("Invalid fleet limit");
  if (problem == Problem::CVRP && (name == "cw" || name == "generalized"))
    return validate(savings(*this, name == "generalized"));
  if (problem == Problem::VRPTW && name == "regret3")
    return validate(vehicle_insertion(*this, Method::Regret3, limit));
  if (name != "farthest" && name != "regret")
    throw std::invalid_argument("Unsupported control for this problem: " + name);
  if (problem == Problem::TSP) return validate(tsp_insertion(*this, name == "regret"));
  return validate(
      vehicle_insertion(*this, name == "regret" ? Method::Regret : Method::Farthest, 0));
}
} // namespace xco
