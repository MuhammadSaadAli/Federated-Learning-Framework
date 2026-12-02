// Command line entry point.
//   fl_sim --config config/star_sync.json [--rounds N] [--agents N] [--seed N] [--csv out.csv]

#include "core/SimulationRunner.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {

void print_usage() {
  std::cout << "Usage: fl_sim --config <file.json> [--rounds N] [--agents N] [--seed N] [--csv <file>]\n"
               "Example configs are in the config/ folder.\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string config_path = "config/star_sync.json";
  int rounds = -1, agents = -1;
  long long seed = -1;
  std::string csv;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << arg << "\n";
        print_usage();
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--config") config_path = next();
    else if (arg == "--rounds") rounds = std::stoi(next());
    else if (arg == "--agents") agents = std::stoi(next());
    else if (arg == "--seed") seed = std::stoll(next());
    else if (arg == "--csv") csv = next();
    else if (arg == "--help" || arg == "-h") { print_usage(); return 0; }
    else { std::cerr << "Unknown argument: " << arg << "\n"; print_usage(); return 2; }
  }

  try {
    fl::SimConfig cfg = fl::SimConfig::from_file(config_path);
    // Command line values win over the config file.
    if (rounds > 0) cfg.rounds = rounds;
    if (agents > 0) cfg.num_agents = agents;
    if (seed >= 0) cfg.seed = static_cast<std::uint64_t>(seed);
    if (!csv.empty()) cfg.output_csv = csv;

    std::printf("Topology: %s | mode: %s | algorithm: %s | agents: %d | rounds: %d | data: %s\n",
                cfg.topology.c_str(), cfg.mode.c_str(), cfg.algorithm.c_str(), cfg.num_agents,
                cfg.rounds, cfg.data.partition.c_str());
    if (cfg.topology == "p2p") std::printf("P2P graph: %s\n", cfg.p2p_graph.c_str());

    fl::SimulationRunner runner(cfg);
    fl::SimulationResult res = runner.run();

    std::printf("\n%6s %10s %10s %12s %10s\n", "round", "test_loss", "test_acc", "consensus", "time_s");
    for (const auto& m : res.metrics) {
      if (std::isnan(m.consensus))
        std::printf("%6d %10.4f %10.4f %12s %10.2f\n", m.round, m.test_loss, m.test_acc, "-", m.elapsed_s);
      else
        std::printf("%6d %10.4f %10.4f %12.5f %10.2f\n", m.round, m.test_loss, m.test_acc, m.consensus,
                    m.elapsed_s);
    }
    std::printf("\nModel parameters: %lld | messages: %zu | traffic: %.2f MB | wall time: %.2f s\n",
                static_cast<long long>(res.num_params), res.comm.messages,
                static_cast<double>(res.comm.bytes) / (1024.0 * 1024.0), res.wall_seconds);
    if (!cfg.output_csv.empty()) std::printf("Metrics written to %s\n", cfg.output_csv.c_str());
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}
