#pragma once
// An Agent owns one local dataset and knows how to train on it. It also contains
// the loops for the three agent behaviours: star (talks to the server), P2P sync
// (barrier rounds with neighbours) and P2P async (no waiting).
// Declarations only. The code is in src/nodes/Agent.cpp.

#include "aggregation/IAggregator.hpp"
#include "communication/ICommunicator.hpp"
#include "core/Config.hpp"
#include "core/Types.hpp"
#include "data/Dataset.hpp"
#include "models/DummyMLP.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <vector>

namespace fl {

// Called by P2P agents after every round so the runner can measure consensus.
using ReportFn = std::function<void(int agent_id, int round, const torch::Tensor& params)>;

struct P2PContext {
  std::vector<int> neighbors;
  IAggregator* aggregator = nullptr;
  int rounds = 0;
  ReportFn report;
};

class Agent {
 public:
  Agent(int id, Dataset data, const SimConfig& cfg);

  int id() const { return id_; }
  std::size_t num_samples() const { return static_cast<std::size_t>(data_.size()); }

  // Local training starting from `start`. Returns the new flat parameters.
  torch::Tensor train(const torch::Tensor& start);

  // Star topology: wait for the server, train, answer.
  void run_star(ICommunicator& comm);

  // P2P sync: train, send to neighbours, wait for ALL of them, aggregate.
  void run_p2p_sync(ICommunicator& comm, const P2PContext& ctx, torch::Tensor params);

  // P2P async: never wait. Merge whatever has arrived, train, send.
  void run_p2p_async(ICommunicator& comm, const P2PContext& ctx, torch::Tensor params);

 private:
  void broadcast(ICommunicator& comm, const P2PContext& ctx, const torch::Tensor& params, int round);
  void simulate_compute_time();

  int id_;
  Dataset data_;
  DummyMLP model_;
  int epochs_;
  int batch_size_;
  double lr_;
  int max_delay_ms_;
  std::mt19937_64 rng_;
};

}  // namespace fl