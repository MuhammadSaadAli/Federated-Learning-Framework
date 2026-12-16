#pragma once
// Reads the config, builds everything (data, model, agents, communicator, aggregator),
// starts the threads and collects the results.
// Declarations only. The code is in src/core/SimulationRunner.cpp.

#include "core/Config.hpp"
#include "core/Types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fl {

// Forward declarations: this header only needs the names, so code that includes it
// (main.cpp, tests) does not have to compile all the node and communication headers.
class Agent;
class IAggregator;
class InMemoryCommunicator;
struct FederatedData;

struct SimulationResult {
  std::vector<RoundMetrics> metrics;
  torch::Tensor final_params;  // star: global model. P2P: mean of all agent models
  CommStats comm;
  double wall_seconds = 0.0;
  std::int64_t num_params = 0;
};

class SimulationRunner {
 public:
  explicit SimulationRunner(SimConfig cfg);

  SimulationResult run();

  const SimConfig& config() const { return cfg_; }

  static void write_csv(const std::string& path, const SimulationResult& r);

 private:
  void run_star(std::vector<std::unique_ptr<Agent>>& agents, InMemoryCommunicator& comm,
                IAggregator& aggregator, const FederatedData& data, const torch::Tensor& init,
                SimulationResult& result);

  void run_p2p(std::vector<std::unique_ptr<Agent>>& agents, InMemoryCommunicator& comm,
               IAggregator& aggregator, const FederatedData& data, const torch::Tensor& init,
               SimulationResult& result);

  // Neighbour lists. "ring": left and right. "mesh": everybody.
  std::vector<std::vector<int>> build_graph() const;

  SimConfig cfg_;
};

}  // namespace fl