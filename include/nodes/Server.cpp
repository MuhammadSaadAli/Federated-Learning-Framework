#include "nodes/Server.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace fl {

Server::Server(const SimConfig& cfg, ICommunicator& comm, IAggregator& aggregator,
               const Dataset& test, torch::Tensor initial_params)
    : cfg_(cfg),
      comm_(comm),
      agg_(aggregator),
      test_(test),
      global_(std::move(initial_params)),
      eval_model_(cfg.model),
      rng_(cfg.seed + 7919ULL) {}

std::vector<RoundMetrics> Server::run_sync() {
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

std::vector<RoundMetrics> Server::run_async() {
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

void Server::send_global(int agent, int round, int version) {
  Message m;
  m.type = MsgType::GlobalModel;
  m.sender = kServerId;
  m.receiver = agent;
  m.round = round;
  m.version = version;
  m.params = global_;
  comm_.send(std::move(m));
}

void Server::stop_agents() {
  for (int a = 0; a < cfg_.num_agents; ++a) {
    Message m;
    m.type = MsgType::Stop;
    m.sender = kServerId;
    m.receiver = a;
    comm_.send(std::move(m));
  }
}

// Blocks until a LocalUpdate arrives. Throws after 60 s so a stuck run does not hang forever.
Message Server::wait_for_update() {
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

std::vector<int> Server::sample_agents(int k) {
  std::vector<int> ids(cfg_.num_agents);
  std::iota(ids.begin(), ids.end(), 0);
  std::shuffle(ids.begin(), ids.end(), rng_);
  ids.resize(k);
  std::sort(ids.begin(), ids.end());
  return ids;
}

RoundMetrics Server::measure(int round, Clock::time_point t0) {
  const EvalResult e = evaluate(eval_model_, global_, test_);
  RoundMetrics rm;
  rm.round = round;
  rm.test_loss = e.loss;
  rm.test_acc = e.acc;
  rm.elapsed_s = std::chrono::duration<double>(Clock::now() - t0).count();
  return rm;
}

}  // namespace fl