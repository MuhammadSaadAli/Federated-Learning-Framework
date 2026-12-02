#pragma once
// Simulation settings, loaded from a small JSON file. Every key is optional.

#include <nlohmann/json.hpp>

#include <cstdint>
#include <fstream>
#include <stdexcept>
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

inline SimConfig SimConfig::from_json(const nlohmann::json& j) {
  SimConfig c;
  c.seed = j.value("seed", c.seed);
  c.topology = j.value("topology", c.topology);
  c.mode = j.value("mode", c.mode);
  c.algorithm = j.value("algorithm", c.algorithm);
  c.num_agents = j.value("num_agents", c.num_agents);
  c.rounds = j.value("rounds", c.rounds);
  c.participation_fraction = j.value("participation_fraction", c.participation_fraction);
  c.local_epochs = j.value("local_epochs", c.local_epochs);
  c.batch_size = j.value("batch_size", c.batch_size);
  c.learning_rate = j.value("learning_rate", c.learning_rate);
  c.max_delay_ms = j.value("max_delay_ms", c.max_delay_ms);
  c.p2p_graph = j.value("p2p_graph", c.p2p_graph);
  c.p2p_same_init = j.value("p2p_same_init", c.p2p_same_init);
  c.output_csv = j.value("output_csv", c.output_csv);

  if (j.contains("model")) {
    const auto& m = j.at("model");
    c.model.input_dim = m.value("input_dim", c.model.input_dim);
    c.model.hidden_dim = m.value("hidden_dim", c.model.hidden_dim);
    c.model.num_classes = m.value("num_classes", c.model.num_classes);
  }
  if (j.contains("data")) {
    const auto& d = j.at("data");
    c.data.total_samples = d.value("total_samples", c.data.total_samples);
    c.data.test_samples = d.value("test_samples", c.data.test_samples);
    c.data.partition = d.value("partition", c.data.partition);
    c.data.dirichlet_alpha = d.value("dirichlet_alpha", c.data.dirichlet_alpha);
    c.data.noise = d.value("noise", c.data.noise);
    c.data.min_samples_per_agent = d.value("min_samples_per_agent", c.data.min_samples_per_agent);
  }
  if (j.contains("async")) {
    const auto& a = j.at("async");
    c.async_cfg.alpha = a.value("alpha", c.async_cfg.alpha);
    c.async_cfg.staleness_exponent = a.value("staleness_exponent", c.async_cfg.staleness_exponent);
  }
  c.validate();
  return c;
}

inline SimConfig SimConfig::from_file(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("Cannot open config file: " + path);
  nlohmann::json j;
  try {
    in >> j;
  } catch (const std::exception& e) {
    throw std::runtime_error("Config file is not valid JSON (" + path + "): " + e.what());
  }
  return from_json(j);
}

inline void SimConfig::validate() const {
  auto fail = [](const std::string& msg) { throw std::invalid_argument("Config error: " + msg); };
  if (topology != "star" && topology != "p2p") fail("topology must be \"star\" or \"p2p\"");
  if (mode != "sync" && mode != "async") fail("mode must be \"sync\" or \"async\"");
  if (p2p_graph != "ring" && p2p_graph != "mesh") fail("p2p_graph must be \"ring\" or \"mesh\"");
  if (data.partition != "iid" && data.partition != "dirichlet")
    fail("data.partition must be \"iid\" or \"dirichlet\"");
  if (num_agents < 2) fail("num_agents must be at least 2");
  if (rounds < 1) fail("rounds must be at least 1");
  if (!(participation_fraction > 0.0 && participation_fraction <= 1.0))
    fail("participation_fraction must be in (0, 1]");
  if (local_epochs < 0) fail("local_epochs must be >= 0");
  if (batch_size < 1) fail("batch_size must be >= 1");
  if (learning_rate <= 0.0) fail("learning_rate must be > 0");
  if (max_delay_ms < 0) fail("max_delay_ms must be >= 0");
  if (model.input_dim < 1 || model.hidden_dim < 1 || model.num_classes < 2)
    fail("model dimensions are invalid (num_classes must be >= 2)");
  if (data.total_samples < num_agents * data.min_samples_per_agent)
    fail("data.total_samples is too small for num_agents * min_samples_per_agent");
  if (data.test_samples < 1) fail("data.test_samples must be >= 1");
  if (data.dirichlet_alpha <= 0.0) fail("data.dirichlet_alpha must be > 0");
  if (async_cfg.alpha <= 0.0 || async_cfg.alpha > 1.0) fail("async.alpha must be in (0, 1]");
  if (async_cfg.staleness_exponent < 0.0) fail("async.staleness_exponent must be >= 0");
}

}  // namespace fl
