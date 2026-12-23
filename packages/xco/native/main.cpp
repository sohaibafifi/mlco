#include "inference.hpp"
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

namespace {
std::string read(const char *path) {
  std::ifstream input(path);
  if (!input) throw std::invalid_argument(std::string("Cannot open ") + path);
  return {std::istreambuf_iterator<char>(input), {}};
}
constexpr auto usage =
    "Usage: xco-native INSTANCE.json (--rule RULE.json | --baseline NAME [--limit N])";
} // namespace
int main(int argc, char **argv) try {
  if (argc == 2 && std::string(argv[1]) == "--help") {
    std::cout << usage << '\n';
    return 0;
  }
  if (argc != 4 && argc != 6) throw std::invalid_argument(usage);
  std::string option = argv[2];
  int limit = 0;
  if (argc == 6) {
    if (option != "--baseline" || std::string(argv[3]) != "regret3" ||
        std::string(argv[4]) != "--limit")
      throw std::invalid_argument(usage);
    size_t used;
    limit = std::stoi(argv[5], &used);
    if (limit <= 0 || used != std::string(argv[5]).size()) throw std::invalid_argument(usage);
  }
  auto x = xco::Instance::parse(read(argv[1]));
  if (option == "--rule")
    std::cout << xco::Rule::parse(read(argv[3])).solve(x).json() << '\n';
  else if (option == "--baseline")
    std::cout << x.baseline(argv[3], limit).json() << '\n';
  else
    throw std::invalid_argument(usage);
  return 0;
} catch (const std::exception &e) {
  std::cerr << "xco-native: " << e.what() << '\n';
  return 2;
}
