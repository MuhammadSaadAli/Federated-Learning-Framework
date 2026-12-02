#pragma once
// Reads the config, builds everything (data, model, agents, communicator, aggregator),
// starts the threads and collects the results.

#include "aggregation/AggregatorFactory.hpp"
#include "communication/InMemoryCommunicator.hpp"
#include "core/Config.hpp"
#include "core/Types.hpp"
#include "data/DummyDataGenerator.hpp"
#include "models/DummyMLP.hpp"
#include "nodes/Agent.hpp"
#include "nodes/Server.hpp"

#include <chrono>
#include <cmath>
#include <exception>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

namespace fl {

struct SimulationResult {
  std::vector<RoundMetrics> metrics;
  torch::Tensor final_params;  // star: global model. P2P: mean of all agent models
  CommStats comm;
  double wall_seconds = 0.0;
  std::int64_t num_params = 0;
};

class SimulationRunner {
 public:
  explicit SimulationRunner(SimConfig cfg) : cfg_(std::move(cfg)) { cfg_.validate(); }

  SimulationResult run() {
    const auto t0 = std::chrono::steady_clock::now();

    // Seeds: model init uses torch's global generator on THIS thread only.
    torch::manual_seed(cfg_.seed);
    // One intra-op thread per tensor op: the parallelism we want is between agents.
    torch::set_num_threads(1);

    DummyDataGenerator gen(cfg_.model, cfg_.data, cfg_.seed);
    FederatedData data = gen.generate(cfg_.num_agents);

    DummyMLP init_model(cfg_.model);
    torch::Tensor init_params = init_model->flat_params();

    auto aggregator = make_aggregator(cfg_);
    InMemoryCommunicator comm;
    for (int a = 0; a < cfg_.num_agents; ++a) comm.register_node(a);
    if (cfg_.topology == "star") comm.register_node(kServerId);

    std::vector<std::unique_ptr<Agent>> agents;
    for (int a = 0; a < cfg_.num_agents; ++a)
      agents.push_back(std::make_unique<Agent>(a, data.clients[a], cfg_));

    SimulationResult result;
    result.num_params = init_model->num_params();

    if (cfg_.topology == "star")
      run_star(agents, comm, *aggregator, data, init_params, result);
    else
      run_p2p(agents, comm, *aggregator, data, init_params, result);

    result.comm = comm.stats();
    result.wall_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!cfg_.output_csv.empty()) write_csv(cfg_.output_csv, result);
    return result;
  }

  const SimConfig& config() const { return cfg_; }

  static void write_csv(const std::string& path, const SimulationResult& r) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot write CSV file: " + path);
    out << "round,test_loss,test_acc,consensus,elapsed_s\n";
    for (const auto& m : r.metrics) {
      out << m.round << ',' << m.test_loss << ',' << m.test_acc << ',';
      if (!std::isnan(m.consensus)) out << m.consensus;
      out << ',' << m.elapsed_s << '\n';
    }
  }

 private:
  // Runs fn on a thread. If it throws, remember the error and wake up everybody else.
  struct ThreadErrors {
    std::mutex m;
    std::exception_ptr first;
    void set(std::exception_ptr e) {
      std::lock_guard<std::mutex> lock(m);
      if (!first) first = e;
    }
  };

  template <class Fn>
  static std::thread spawn(ICommunicator& comm, ThreadErrors& errors, Fn fn) {
    return std::thread([&comm, &errors, fn]() mutable {
      try {
        // Autograd mode is per thread, so each agent thread gets the default (enabled).
        torch::set_num_threads(1);
        fn();
      } catch (...) {
        errors.set(std::current_exception());
        comm.shutdown();
      }
    });
  }

  void run_star(std::vector<std::unique_ptr<Agent>>& agents, InMemoryCommunicator& comm,
                IAggregator& aggregator, const FederatedData& data, const torch::Tensor& init,
                SimulationResult& result) {
    ThreadErrors errors;
    std::vector<std::thread> threads;
    for (auto& agent : agents) {
      Agent* a = agent.get();
      threads.push_back(spawn(comm, errors, [a, &comm] { a->run_star(comm); }));
    }

    Server server(cfg_, comm, aggregator, data.test, init);
    try {
      result.metrics = (cfg_.mode == "sync") ? server.run_sync() : server.run_async();
    } catch (...) {
      errors.set(std::current_exception());
      comm.shutdown();
    }
    for (auto& t : threads) t.join();
    if (errors.first) std::rethrow_exception(errors.first);
    result.final_params = server.global_params().clone();
  }

  void run_p2p(std::vector<std::unique_ptr<Agent>>& agents, InMemoryCommunicator& comm,
               IAggregator& aggregator, const FederatedData& data, const torch::Tensor& init,
               SimulationResult& result) {
    const auto neighbors = build_graph();

    // Reports from all agents: round -> agent -> params.
    std::mutex log_mutex;
    std::map<int, std::map<int, torch::Tensor>> log;
    ReportFn report = [&](int agent, int round, const torch::Tensor& p) {
      std::lock_guard<std::mutex> lock(log_mutex);
      log[round][agent] = p.clone();
    };

    // Starting models: same for everyone, or a different random one per agent.
    std::vector<torch::Tensor> starts;
    for (int a = 0; a < cfg_.num_agents; ++a) {
      if (cfg_.p2p_same_init) {
        starts.push_back(init.clone());
      } else {
        DummyMLP m(cfg_.model);  // uses the global torch RNG, on this thread, so it is reproducible
        starts.push_back(m->flat_params());
      }
    }

    const auto t0 = std::chrono::steady_clock::now();
    ThreadErrors errors;
    std::vector<std::thread> threads;
    for (int a = 0; a < cfg_.num_agents; ++a) {
      Agent* agent = agents[a].get();
      P2PContext ctx;
      ctx.neighbors = neighbors[a];
      ctx.aggregator = &aggregator;
      ctx.rounds = cfg_.rounds;
      ctx.report = report;
      torch::Tensor start = starts[a];
      const bool sync = (cfg_.mode == "sync");
      threads.push_back(spawn(comm, errors, [agent, &comm, ctx, start, sync] {
        if (sync)
          agent->run_p2p_sync(comm, ctx, start);
        else
          agent->run_p2p_async(comm, ctx, start);
      }));
    }
    for (auto& t : threads) t.join();
    if (errors.first) std::rethrow_exception(errors.first);
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    // Measure after the run: test accuracy of the mean model + how far agents are from each other.
    DummyMLP eval_model(cfg_.model);
    for (const auto& [round, per_agent] : log) {
      std::vector<torch::Tensor> ps;
      for (const auto& kv : per_agent) ps.push_back(kv.second);
      torch::Tensor mean = torch::stack(ps).mean(0);
      double sq = 0.0;
      for (const auto& p : ps) sq += (p - mean).pow(2).sum().item<double>();

      const EvalResult e = evaluate(eval_model, mean, data.test);
      RoundMetrics rm;
      rm.round = round;
      rm.test_loss = e.loss;
      rm.test_acc = e.acc;
      rm.consensus = std::sqrt(sq / static_cast<double>(ps.size()));
      rm.elapsed_s = elapsed * (round + 1) / cfg_.rounds;  // agents run free, so this is only approximate
      result.metrics.push_back(rm);
    }

    std::vector<torch::Tensor> finals;
    for (const auto& kv : log.rbegin()->second) finals.push_back(kv.second);
    result.final_params = torch::stack(finals).mean(0);
  }

  // Neighbour lists. "ring": left and right. "mesh": everybody.
  std::vector<std::vector<int>> build_graph() const {
    const int n = cfg_.num_agents;
    std::vector<std::vector<int>> nb(n);
    for (int i = 0; i < n; ++i) {
      std::set<int> s;
      if (cfg_.p2p_graph == "mesh") {
        for (int j = 0; j < n; ++j) s.insert(j);
      } else {
        s.insert((i + 1) % n);
        s.insert((i + n - 1) % n);
      }
      s.erase(i);
      nb[i].assign(s.begin(), s.end());
    }
    return nb;
  }

  SimConfig cfg_;
};

}  // namespace fl
