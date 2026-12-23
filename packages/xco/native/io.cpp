#include "inference.hpp"
#include "workspace.hpp"
#include <nlohmann/json.hpp>
#include <set>

namespace xco {
using namespace std;
namespace {
using Json = nlohmann::json;

Json read(const string &text) {
  // Bound nesting before recursive tree decoding; JSON is data, never code.
  return Json::parse(text, [](int depth, Json::parse_event_t, Json &) {
    if (depth > 256) throw invalid_argument("Too much JSON nesting");
    return true;
  });
}

double number(const Json &v) {
  if (!v.is_number() || !isfinite(v.get<double>()))
    throw invalid_argument("Expected a finite number");
  return v.get<double>();
}
const Json &array(const Json &v, size_t count) {
  if (!v.is_array() || v.size() != count) throw invalid_argument("Unexpected JSON array length");
  return v;
}

// Kernel order, not file order. Feature ablations and reordered subsets map by name.
vector<string> concepts(Problem problem) {
  if (problem == Problem::TSP)
    return {"delta",     "delta_gap", "edge_rank", "edge_excess", "regret",  "tour_dist",
            "isolation", "edge_len",  "near_end",  "crossings",   "on_hull", "progress"};
  vector<string> names = {
      "delta",     "depot_dist", "load_after",       "fit_routes",  "contested",
      "potential", "near_end",   "edge_len",         "demand",      "isolation",
      "regret",    "new_route",  "opportunity_cost", "flexibility", "fragmentation",
      "gs_detour", "gs_break",   "gs_partner"};
  if (problem == Problem::CVRP) names.push_back("gs_mutual");
  names.insert(names.end(), {"gs_regret", "gs_lost"});
  if (problem == Problem::VRPTW)
    names.insert(names.end(), {"start_frac", "end_frac", "window_width", "wait", "push", "slack",
                               "consumed", "depot_delay", "positions", "own_slack", "suffix_slack",
                               "append", "tw_self_impact", "tw_external_impact", "tw_incompatible",
                               "tw_mean_detour", "tw_mean_push", "tw_regret", "tw_lost"});
  return names;
}

// Monotone chain over unique coordinates. Mark all copies of extreme points.
vector<double> hull_flags(const vector<double> &xy) {
  using Point = pair<double, double>;
  vector<Point> points;
  for (size_t i = 0; i < xy.size(); i += 2) points.emplace_back(xy[i], xy[i + 1]);
  auto sorted = points;
  sort(sorted.begin(), sorted.end());
  sorted.erase(unique(sorted.begin(), sorted.end()), sorted.end());
  set<Point> vertices;
  for (int pass = 0; pass < 2; ++pass) {
    vector<Point> chain;
    for (auto c : sorted) {
      while (chain.size() >= 2) {
        auto a = chain[chain.size() - 2], b = chain.back();
        if ((b.first - a.first) * (c.second - a.second) >
            (b.second - a.second) * (c.first - a.first))
          break;
        chain.pop_back();
      }
      chain.push_back(c);
    }
    vertices.insert(chain.begin(), chain.end());
    reverse(sorted.begin(), sorted.end());
  }
  vector<double> flags;
  for (auto p : points) flags.push_back(vertices.count(p));
  return flags;
}
} // namespace

Rule Rule::parse(const string &text) try {
  auto data = read(text);
  if (data.at("schema") != "neuro-co-xco/v1") throw invalid_argument("Invalid XCO rule schema");
  Rule result;
  const auto &problem = data.at("construction");
  result.tsp_impact = problem == "tsp_impact";
  if (problem == "tsp" || result.tsp_impact)
    result.problem = Problem::TSP;
  else if (problem == "cvrp_empty")
    result.problem = Problem::CVRP;
  else if (problem == "cvrptw_empty")
    result.problem = Problem::VRPTW;
  else
    throw invalid_argument("Native inference requires tsp, tsp_impact, cvrp_empty or cvrptw_empty");
  result.probability = data.at("scoring") == "probability";
  if (!result.probability && data.at("scoring") != "logit")
    throw invalid_argument("Invalid rule scoring");
  auto names = concepts(result.problem);
  if (result.tsp_impact) names.insert(names.end(), {"sharpness", "max_displacement"});
  const size_t width = names.size() + 2;
  const auto &selected = data.at("concepts");
  if (!selected.is_array() || selected.empty()) throw invalid_argument("Missing concepts");
  vector<size_t> cols;
  for (const auto &key : selected) {
    auto i = find(names.begin(), names.end(), key.get<string>());
    if (i == names.end())
      throw invalid_argument("Unsupported native concept: " + key.get<string>());
    size_t col = i - names.begin();
    if (find(cols.begin(), cols.end(), col) != cols.end())
      throw invalid_argument("Duplicate concept");
    cols.push_back(col);
  }
  auto &tree = result.tree;
  auto visit = [&](auto &self, const Json &node) -> size_t {
    if (!node.is_object() || node.size() != 4) throw invalid_argument("Invalid rule node");
    size_t start = tree.size();
    if (start + width > numeric_limits<int>::max()) throw invalid_argument("Tree index overflow");
    tree.resize(start + width);
    if (node.contains("concept")) {
      auto it = find(selected.begin(), selected.end(), node.at("concept"));
      if (it == selected.end()) throw invalid_argument("Unknown split concept");
      tree[start] = cols[it - selected.begin()];
      tree[start + 1] = number(node.at("threshold"));
      tree[start + 2] = self(self, node.at("left"));
      tree[start + 3] = self(self, node.at("right"));
    } else {
      tree[start] = -1;
      double bias = number(node.at("bias"));
      auto &weights = array(node.at("weights"), cols.size());
      auto &scale = array(node.at("scale"), cols.size());
      auto &mean = array(node.at("mean"), cols.size());
      for (size_t j = 0; j < cols.size(); ++j) {
        double unit = number(scale[j]);
        if (unit <= 0) throw invalid_argument("Expected positive scales");
        double slope = number(weights[j]) / unit;
        bias -= slope * number(mean[j]);
        if (!isfinite(slope) || !isfinite(bias))
          throw invalid_argument("Nonfinite raw coefficient");
        tree[start + 1 + cols[j]] = slope;
      }
      tree[start + width - 1] = bias;
    }
    return start / width;
  };
  visit(visit, data.at("root"));
  return result;
} catch (const Json::exception &e) {
  throw invalid_argument(string("Invalid rule JSON: ") + e.what());
}

Instance Instance::parse(const string &text) try {
  auto data = read(text);
  const auto &coords = data.at("coords");
  if (!coords.is_array() || !indexable(coords.size()))
    throw invalid_argument("Invalid number of coordinates");
  for (auto it = data.begin(); it != data.end(); ++it) {
    static const set<string> keys{"problem",
                                  "coords",
                                  "demand",
                                  "capacity",
                                  "time_windows",
                                  "service_time",
                                  "distance_convention",
                                  "cost_matrix"};
    if (!keys.count(it.key())) throw invalid_argument("Unknown instance field: " + it.key());
  }
  int n = int(coords.size());
  Instance x{};
  x.n = n;
  const auto &p = data.at("problem");
  if (p == "tsp")
    x.problem = Problem::TSP;
  else if (p == "cvrp")
    x.problem = Problem::CVRP;
  else if (p == "cvrptw")
    x.problem = Problem::VRPTW;
  else
    throw invalid_argument("Expected tsp, cvrp or cvrptw");
  for (auto &row : coords)
    for (auto &v : array(row, 2)) x.xy.push_back(number(v));
  auto convention = data.value("distance_convention", string("euclidean"));
  if (convention == "explicit") {
    for (auto &row : array(data.at("cost_matrix"), n))
      for (auto &v : array(row, n)) x.D.push_back(number(v));
  } else {
    if ((convention != "euclidean" && convention != "euc_2d") || !data["cost_matrix"].is_null())
      throw invalid_argument("Invalid distance convention or unexpected cost matrix");
    x.D.resize(size_t(n) * n);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < i; ++j) {
        double dx = x.xy[2 * i] - x.xy[2 * j], dy = x.xy[2 * i + 1] - x.xy[2 * j + 1];
        double d = sqrt(dx * dx + dy * dy);
        x.D[i * n + j] = x.D[j * n + i] = convention == "euc_2d" ? floor(d + 0.5) : d;
      }
  }
  if (x.problem == Problem::TSP) {
    if (!data["demand"].is_null() || !data["capacity"].is_null())
      throw invalid_argument("Unexpected TSP capacity or demand");
    x.hull = hull_flags(x.xy);
  } else {
    x.capacity = number(data.at("capacity"));
    for (auto &v : array(data.at("demand"), n)) x.attributes.push_back(number(v));
  }
  if (x.problem == Problem::VRPTW) {
    for (int c = 0; c < 2; ++c)
      for (auto &window : array(data.at("time_windows"), n))
        x.attributes.push_back(number(array(window, 2)[c]));
    if (data["service_time"].is_null())
      x.attributes.resize(4 * n);
    else
      for (auto &v : array(data.at("service_time"), n)) x.attributes.push_back(number(v));
  } else if (!data["time_windows"].is_null() || !data["service_time"].is_null())
    throw invalid_argument("Time windows require cvrptw");
  x.check();
  return x;
} catch (const Json::exception &e) {
  throw invalid_argument(string("Invalid instance JSON: ") + e.what());
}

string Solution::json() const {
  return Json{{"routes", routes}, {"objective", objective}, {"explanations", nullptr}}.dump();
}
} // namespace xco
