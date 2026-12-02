#pragma once
// The central server of the star topology. It runs on the calling thread.

#include "aggregation/IAggregator.hpp"
#include "communication/ICommunicator.hpp"
#include "core/Config.hpp"
#include "core/Types.hpp"
#include "data/Dataset.hpp"
#include "models/DummyMLP.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace fl {

class Server {
 public:
  Server(const SimConfig& cfg, ICommunicator& comm, IAggregator& aggregator, const Dataset& test,
         torch::Tensor initial_params)
      : cfg_(cfg),
        comm_(comm),
        agg_(aggregator),
        test_(test),
        global_(std::move(initial_params)),
        eval_model_(cfg.model),
        rng_(cfg.seed + 7919ULL) {}

  const torch::Tensor& global_params() const { return global_; }

  // Sync FedAvg: every round a fraction C of agents trains, the server waits for all of them.
  std::vector<RoundMetrics> run_sync() {
    std::vector<RoundMetrics> out;
    const int k = std::max(1, static_cast<int>(std::ceil(cfg_.participation_fraction * cfg_.num_agents)));
    const auto t0 = Clock::now();

    for (int r = 0; r < cfg_.rounds; ++r) {
      std::vector<int> selected = sample_agents(k);
      for (int a : selected) send_global(a, r, r);

      std::vector<Contribution> cs;
      while (static_cast<int>(cs.size()) < k) {
        Message m = wait_for_update();
        if (m.round != r) continue;  // cannot happen in sync mode, but ignore stray messages
        cs.push_back({std::move(m.params), m.num_samples, 0, m.sender});
      }
      // Fixed order => the same float result in every run.
      std::sort(cs.begin(), cs.end(),
                [](const Contribution& a, const Contribution& b) { return a.sender < b.sender; });
      global_ = agg_.aggregate(global_, cs);
      out.push_back(measure(r, t0));
    }
    stop_agents();
    return out;
  }

  // Async: merge every update the moment it arrives, then send that agent the new model.
  // One "round" in the output = num_agents merged updates, so it is comparable with sync.
  std::vector<RoundMetrics> run_async() {
    std::vector<RoundMetrics> out;
    const int total_updates = cfg_.rounds * cfg_.num_agents;
    const auto t0 = Clock::now();
    int version = 0;

    for (int a = 0; a < cfg_.num_agents; ++a) send_global(a, 0, version);

    for (int u = 1; u <= total_updates; ++u) {
      Message m = wait_for_update();
      const int staleness = version - m.version;  // how many merges happened while the agent trained
      global_ = agg_.merge_async(global_, {std::move(m.params), m.num_samples, staleness, m.sender});
      ++version;
      if (u < total_updates) send_global(m.sender, 0, version);
      if (u % cfg_.num_agents == 0) out.push_back(measure(u / cfg_.num_agents - 1, t0));
    }
    stop_agents();
    return out;
  }

 private:
  using Clock = std::chrono::steady_clock;

  void send_global(int agent, int round, int version) {
    Message m;
    m.type = MsgType::GlobalModel;
    m.sender = kServerId;
    m.receiver = agent;
    m.round = round;
    m.version = version;
    m.params = global_;
    comm_.send(std::move(m));
  }

  void stop_agents() {
    for (int a = 0; a < cfg_.num_agents; ++a) {
      Message m;
      m.type = MsgType::Stop;
      m.sender = kServerId;
      m.receiver = a;
      comm_.send(std::move(m));
    }
  }

  // Blocks until a LocalUpdate arrives. Throws after 60 s so a stuck run does not hang forever.
  Message wait_for_update() {
    const auto deadline = Clock::now() + std::chrono::seconds(60);
    Message m;
    while (true) {
      if (comm_.receive(kServerId, m, std::chrono::milliseconds(100))) {
        if (m.type == MsgType::LocalUpdate) return m;
        continue;
      }
      if (comm_.is_shutdown()) throw std::runtime_error("Server: simulation was shut down (an agent failed)");
      if (Clock::now() > deadline) throw std::runtime_error("Server: timed out waiting for an agent update");
    }
  }

  std::vector<int> sample_agents(int k) {
    std::vector<int> ids(cfg_.num_agents);
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), rng_);
    ids.resize(k);
    std::sort(ids.begin(), ids.end());
    return ids;
  }

  RoundMetrics measure(int round, Clock::time_point t0) {
    const EvalResult e = evaluate(eval_model_, global_, test_);
    RoundMetrics rm;
    rm.round = round;
    rm.test_loss = e.loss;
    rm.test_acc = e.acc;
    rm.elapsed_s = std::chrono::duration<double>(Clock::now() - t0).count();
    return rm;
  }

  SimConfig cfg_;
  ICommunicator& comm_;
  IAggregator& agg_;
  const Dataset& test_;
  torch::Tensor global_;
  DummyMLP eval_model_;
  std::mt19937_64 rng_;
};

}  // namespace fl
