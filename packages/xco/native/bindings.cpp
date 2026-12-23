#include "inference.hpp"
#include "insertion.hpp"
#include "time_windows.hpp"
#include "tsp.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <future>
#include <vector>

namespace py = pybind11;
namespace {
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Index = py::ssize_t;

void require(bool ok, const char *why) {
  if (!ok) throw std::invalid_argument(why);
}

// Check the complete packed representation before starting workers. Forward-only
// child indices guarantee termination; padding rows are zero-valued leaves.
void validate_trees(const Array &trees, Index nodes, Index width) {
  require(nodes <= std::numeric_limits<int>::max() / width, "Tree index overflow");
  for (Index i = 0; i < trees.size(); i += width) {
    const double *row = trees.data() + i;
    for (Index j = 0; j < width; ++j) require(std::isfinite(row[j]), "Nonfinite tree parameter");
    if (row[0] == -1) continue;
    require(row[0] >= 0 && row[0] < width - 2 && std::floor(row[0]) == row[0],
            "Invalid split feature");
    for (int child : {2, 3}) {
      double id = row[child];
      require(id > (i / width) % nodes && id < nodes && std::floor(id) == id,
              "Invalid split child");
    }
  }
}

template <class Worker> void parallel(Index lanes, Worker work) {
  // Join even on worker exceptions; workers touch only the validated raw arrays.
  std::vector<std::future<void>> pool;
  for (Index lane = 1; lane < lanes; ++lane)
    pool.push_back(std::async(std::launch::async, work, lane));
  work(0);
  for (auto &job : pool) job.get();
}

py::tuple evaluate(Array distances, Array demand, double capacity, Array trees, int workers) {
  require(workers > 0 && workers <= 128, "Expected 1 to 128 workers");
  require(distances.ndim() == 3 && demand.ndim() == 2, "Expected batched inputs");
  const Index batch = demand.shape(0), n = demand.shape(1);
  require(batch > 0 && xco::indexable(n) && distances.shape(0) == batch &&
              distances.shape(1) == n && distances.shape(2) == n,
          "Expected matching matrices for at least one customer");
  // Match Python load checks exactly: integral loads, tolerance strictly below 1.
  require(capacity >= 1 && capacity < 1e9 && std::floor(capacity) == capacity,
          "Expected positive integer capacity below 1e9");
  for (Index i = 0; i < demand.size(); ++i) {
    const double value = demand.data()[i];
    require(value >= 0 && value <= capacity && value == std::floor(value) && (i % n || value == 0),
            "Expected integer demands within capacity and depot demand zero");
    const auto base = i / n * n * n;
    for (Index j = 0; j < n; ++j) {
      double d = distances.data()[i * n + j];
      require(d >= 0 && d < 1e100 && (j != i % n || d == 0) &&
                  d == distances.data()[base + j * n + i % n],
              "Expected finite symmetric distances and zero diagonal");
    }
  }
  const bool paired = trees.ndim() == 4;
  require(trees.ndim() == 3 || (paired && trees.shape(1) == batch), "Invalid tree batch");
  const Index count = trees.shape(0), nodes = trees.shape(trees.ndim() - 2);
  const Index width = trees.shape(trees.ndim() - 1);
  require(count > 0 && nodes > 0 && (width == 17 || width == 22 || width == 23),
          "Unsupported packed tree layout");
  validate_trees(trees, nodes, width);
  auto solve = width == 17 ? xco::run<15> : width == 22 ? xco::run<20> : xco::run<21>;
  py::array_t<double> costs({count, batch});
  py::array_t<int> routes({count, batch, 2 * n});
  auto *out = routes.mutable_data();
  std::fill_n(out, routes.size(), 0);
  auto *cost = costs.mutable_data();
  const auto *D = distances.data(), *d = demand.data(), *rules = trees.data();
  const Index tasks = count * batch;
  const Index lanes = std::min<Index>(workers, tasks);
  auto work = [=](Index lane) {
    xco::Workspace workspace(static_cast<int>(n));
    for (Index i = lane; i < tasks; i += lanes) {
      const Index item = i % batch, tree = paired ? i : i / batch;
      cost[i] = solve(static_cast<int>(n), D + item * n * n, d + item * n, capacity,
                      {rules + tree * nodes * width}, out + i * 2 * n, workspace);
    }
  };
  parallel(lanes, work);
  return py::make_tuple(costs, routes);
}
// A 3-D population shares all cases. With 4-D input, each case receives its
// own pair of perturbed policies. Only split discovery needs a decision trace.
py::tuple evaluate_tw(Array distances, Array times, Array capacities, Array trees, int workers,
                      bool audit) {
  require(workers > 0 && workers <= 128, "Expected 1 to 128 workers");
  require(distances.ndim() == 3 && times.ndim() == 3 && capacities.ndim() == 1,
          "Expected batched distances, customer attributes and capacities");
  const Index batch = distances.shape(0), n = distances.shape(1);
  require(batch > 0 && xco::indexable(n) && distances.shape(2) == n && times.shape(0) == batch &&
              times.shape(1) == 4 && times.shape(2) == n && capacities.shape(0) == batch,
          "Invalid CVRPTW inputs");
  const bool paired = trees.ndim() == 4;
  require(trees.ndim() == 3 || (paired && trees.shape(1) == batch), "Invalid tree batch");
  const Index count = trees.shape(0), nodes = trees.shape(trees.ndim() - 2);
  constexpr Index width = xco::tw::Features + 2;
  require(count > 0 && nodes > 0 && trees.shape(trees.ndim() - 1) == width, "Invalid CVRPTW tree");
  validate_trees(trees, nodes, width);
  const auto *D = distances.data(), *attrs = times.data(), *Q = capacities.data(),
             *rules = trees.data();
  for (Index b = 0; b < batch; ++b) {
    const auto *d = attrs + b * 4 * n, *ready = d + n, *due = ready + n, *service = due + n,
               *costs = D + b * n * n;
    require(Q[b] > 0 && Q[b] < 1e100 && d[0] == 0 && due[0] > 0, "Invalid capacity or depot");
    for (Index i = 0; i < n; ++i) {
      require(d[i] >= 0 && d[i] <= Q[b] && ready[i] >= 0 && due[i] >= ready[i] && due[i] < 1e100 &&
                  service[i] >= 0 && service[i] < 1e100,
              "Invalid demand, window or service");
      for (Index j = 0; j < n; ++j) {
        double value = costs[i * n + j];
        require(value >= 0 && value < 1e100 && value == costs[j * n + i] && (i != j || value == 0),
                "Invalid distance matrix");
      }
      if (i) {
        double start = std::max(ready[i], ready[0] + service[0] + costs[i]);
        require(start <= due[i] + 1e-9 * due[0] &&
                    start + service[i] + costs[i] <= due[0] + 1e-9 * due[0],
                "Infeasible single-customer route");
      }
    }
  }
  py::array_t<double> costs({count, batch});
  py::array_t<int> routes({count, batch, 2 * n});
  py::array_t<double> trace;
  if (audit) trace = py::array_t<double>({count, batch, n - 1, Index(xco::tw::Trace)});
  auto *out = routes.mutable_data();
  std::fill_n(out, routes.size(), 0);
  auto *cost = costs.mutable_data(), *log = audit ? trace.mutable_data() : nullptr;
  const Index tasks = count * batch, lanes = std::min<Index>(workers, tasks);
  parallel(lanes, [=](Index lane) {
    xco::tw::Workspace workspace(static_cast<int>(n));
    for (Index i = lane; i < tasks; i += lanes) {
      const Index item = i % batch, tree = paired ? i : i / batch;
      cost[i] = xco::tw::run(static_cast<int>(n), D + item * n * n, attrs + item * 4 * n, Q[item],
                             {rules + tree * nodes * width}, out + i * 2 * n, workspace,
                             audit ? log + i * (n - 1) * xco::tw::Trace : nullptr);
    }
  });
  return py::make_tuple(costs, routes, audit ? py::object(trace) : py::none());
}

py::tuple evaluate_tsp(Array distances, Array xy, Array hull, Array trees, int workers) {
  require(workers > 0 && workers <= 128, "Expected 1 to 128 workers");
  require(distances.ndim() == 3 && xy.ndim() == 3 && hull.ndim() == 2,
          "Expected batched TSP inputs");
  const Index batch = distances.shape(0), n = distances.shape(1);
  require(batch > 0 && xco::indexable(n) && distances.shape(2) == n && xy.shape(0) == batch &&
              xy.shape(1) == n && xy.shape(2) == 2 && hull.shape(0) == batch && hull.shape(1) == n,
          "Invalid TSP batch");
  const bool paired = trees.ndim() == 4;
  require(trees.ndim() == 3 || (paired && trees.shape(1) == batch), "Invalid tree batch");
  const Index count = trees.shape(0), nodes = trees.shape(trees.ndim() - 2);
  const Index width = trees.shape(trees.ndim() - 1);
  require(count > 0 && nodes > 0 &&
              (width == xco::tsp::Width + 2 || width == xco::tsp::ImpactWidth + 2),
          "Invalid TSP tree");
  auto solve = width == xco::tsp::Width + 2 ? xco::tsp::run<xco::tsp::Width>
                                            : xco::tsp::run<xco::tsp::ImpactWidth>;
  validate_trees(trees, nodes, width);
  const auto *D = distances.data(), *coords = xy.data(), *flags = hull.data(),
             *rules = trees.data();
  for (Index i = 0; i < batch * n; ++i) {
    require((flags[i] == 0 || flags[i] == 1) && std::abs(coords[2 * i]) < 1e50 &&
                std::abs(coords[2 * i + 1]) < 1e50,
            "Invalid coordinates or hull flag");
    for (Index j = 0; j < n; ++j) {
      double d = D[i * n + j];
      require(d >= 0 && d < 1e100 && (i % n != j || d == 0) &&
                  d == D[i / n * n * n + j * n + i % n],
              "Invalid distance matrix");
    }
  }
  py::array_t<double> costs({count, batch});
  py::array_t<int> tours({count, batch, n});
  auto *out = tours.mutable_data();
  auto *cost = costs.mutable_data();
  const Index tasks = count * batch, lanes = std::min<Index>(workers, tasks);
  parallel(lanes, [=](Index lane) {
    xco::tsp::Workspace workspace(static_cast<int>(n));
    for (Index i = lane; i < tasks; i += lanes) {
      const Index item = i % batch, tree = paired ? i : i / batch;
      cost[i] = solve(static_cast<int>(n), D + item * n * n, coords + item * n * 2,
                      flags + item * n, {rules + tree * nodes * width}, out + i * n, workspace);
    }
  });
  return py::make_tuple(costs, tours);
}

// Copy once before the timed run; never hold pointers to mutable NumPy buffers.
xco::Instance instance(Array distances, Array attributes, double capacity, Array hull) {
  require(distances.ndim() == 2 && xco::indexable(distances.shape(0)) &&
              distances.shape(0) == distances.shape(1),
          "Expected a square distance matrix");
  int n = int(distances.shape(0));
  xco::Instance x{};
  x.n = n;
  x.D.assign(distances.data(), distances.data() + distances.size());
  if (hull.size()) {
    require(attributes.ndim() == 2 && attributes.shape(0) == n && attributes.shape(1) == 2 &&
                hull.ndim() == 1 && hull.shape(0) == n,
            "Invalid TSP geometry");
    x.problem = xco::Problem::TSP;
    x.xy.assign(attributes.data(), attributes.data() + 2 * n);
    x.hull.assign(hull.data(), hull.data() + n);
  } else {
    require((attributes.ndim() == 1 && attributes.shape(0) == n) ||
                (attributes.ndim() == 2 && attributes.shape(0) == 4 && attributes.shape(1) == n),
            "Expected demands or four rows of customer attributes");
    x.problem = attributes.ndim() == 1 ? xco::Problem::CVRP : xco::Problem::VRPTW;
    x.capacity = capacity;
    x.attributes.assign(attributes.data(), attributes.data() + attributes.size());
  }
  x.check();
  return x;
}
} // namespace

PYBIND11_MODULE(_xco_native, module) {
  py::class_<xco::Solution>(module, "Solution")
      .def_readonly("routes", &xco::Solution::routes)
      .def_readonly("objective", &xco::Solution::objective);
  py::class_<xco::Instance>(module, "Instance")
      .def(py::init(&instance))
      .def_static("from_json", &xco::Instance::parse)
      .def("baseline", &xco::Instance::baseline, py::arg("name"), py::arg("limit") = 0,
           py::call_guard<py::gil_scoped_release>());
  py::class_<xco::Rule>(module, "Rule")
      .def_static("from_json", &xco::Rule::parse)
      .def("solve", &xco::Rule::solve, py::call_guard<py::gil_scoped_release>());
  module.def("evaluate_tsp", &evaluate_tsp, "Evaluate packed trees against TSP instances.");
  module.def("evaluate_tw", &evaluate_tw, "Evaluate packed trees against CVRPTW instances.");
  module.def("evaluate", &evaluate, "Evaluate packed trees against a batch of CVRP instances.");
}
