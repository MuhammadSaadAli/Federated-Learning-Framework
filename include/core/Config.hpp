#pragma once
// Simulation settings, loaded from a small JSON file. Every key is optional.
// This header only declares things. The code is in src/core/Config.cpp.

#include <nlohmann/json.hpp>

#include <cstdint>
#include <string>

namespace fl {

struct ModelConfig {
  int input_dim = 20;
  int hidden_dim = 32;
  int num_classes = 4;
};

struct DataConfig {
  int total_samples = 2000;  // training samples shared between all agents
  int test_samples = 1000;   // global test set (server / evaluation only)
  std::string partition = "iid";  // "iid" or "dirichlet"
  double dirichlet_alpha = 0.5;   // smaller = more non-IID
  double noise = 1.0;             // std of the noise around each class centre
  int min_samples_per_agent = 10;
};

struct AsyncConfig {
  double alpha = 0.6;               // base mixing weight of one async update
  double staleness_exponent = 0.5;  // weight = alpha / (1 + staleness)^exponent
};

struct SimConfig {
  std::uint64_t seed = 42;
  std::string topology = "star";    // "star" or "p2p"
  std::string mode = "sync";        // "sync" or "async"
  std::string algorithm = "fedavg";

  int num_agents = 8;
  int rounds = 30;
  double participation_fraction = 1.0;  // star + sync only
  int local_epochs = 1;                 // 0 = no training (pure gossip, good for consensus tests)
  int batch_size = 32;
  double learning_rate = 0.05;
  int max_delay_ms = 0;  // fake compute time per agent, makes agents different speeds

  std::string p2p_graph = "ring";  // "ring" or "mesh"
  bool p2p_same_init = true;       // false: every agent starts from a different random model

  ModelConfig model;
  DataConfig data;
  AsyncConfig async_cfg;

  std::string output_csv;  // empty = do not write a CSV

  static SimConfig from_json(const nlohmann::json& j);
  static SimConfig from_file(const std::string& path);
  void validate() const;
};

}  // namespace fl