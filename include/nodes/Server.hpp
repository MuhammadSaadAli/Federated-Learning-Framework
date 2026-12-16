#pragma once
// The central server of the star topology. It runs on the calling thread.
// Declarations only. The code is in src/nodes/Server.cpp.

#include "aggregation/IAggregator.hpp"
#include "communication/ICommunicator.hpp"
#include "core/Config.hpp"
#include "core/Types.hpp"
#include "data/Dataset.hpp"
#include "models/DummyMLP.hpp"

#include <chrono>
#include <random>
#include <vector>

namespace fl {

class Server {
 public:
  Server(const SimConfig& cfg, ICommunicator& comm, IAggregator& aggregator, const Dataset& test,
         torch::Tensor initial_params);

  const torch::Tensor& global_params() const { return global_; }

  // Sync FedAvg: every round a fraction C of agents trains, the server waits for all of them.
  std::vector<RoundMetrics> run_sync();

  // Async: merge every update the moment it arrives, then send that agent the new model.
  // One "round" in the output = num_agents merged updates, so it is comparable with sync.
  std::vector<RoundMetrics> run_async();

 private:
  using Clock = std::chrono::steady_clock;

  void send_global(int agent, int round, int version);
  void stop_agents();
  Message wait_for_update();
  std::vector<int> sample_agents(int k);
  RoundMetrics measure(int round, Clock::time_point t0);

  SimConfig cfg_;
  ICommunicator& comm_;
  IAggregator& agg_;
  const Dataset& test_;
  torch::Tensor global_;
  DummyMLP eval_model_;
  std::mt19937_64 rng_;
};

}  // namespace fl