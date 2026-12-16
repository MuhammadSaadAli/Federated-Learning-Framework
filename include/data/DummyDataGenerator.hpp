#pragma once
// Makes a synthetic classification problem (Gaussian blobs, one per class) and
// splits it between agents. This is the "dummy data" used to validate the framework.
// Declarations only. The code is in src/data/DummyDataGenerator.cpp.

#include "core/Config.hpp"
#include "data/Dataset.hpp"

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace fl {

class DummyDataGenerator {
 public:
  DummyDataGenerator(const ModelConfig& model, const DataConfig& data, std::uint64_t seed);

  FederatedData generate(int num_agents);

 private:
  struct Pool {
    std::vector<float> features;  // row-major [n, input_dim]
    std::vector<std::int64_t> labels;
  };

  Pool make_pool(int n);
  static std::vector<std::int64_t> all_indices(std::size_t n);
  Dataset to_dataset(const Pool& p, const std::vector<std::int64_t>& idx) const;

  // IID: shuffle everything, then cut into equal pieces.
  std::vector<std::vector<std::int64_t>> partition_iid(const Pool& p, int num_agents);
  // Non-IID: per class, split samples between agents with Dirichlet(alpha) proportions.
  std::vector<std::vector<std::int64_t>> partition_dirichlet(const Pool& p, int num_agents);

  ModelConfig model_;
  DataConfig data_;
  std::mt19937_64 rng_;
  std::vector<float> centres_;
};

}  // namespace fl