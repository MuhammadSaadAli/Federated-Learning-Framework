#pragma once
// Makes a synthetic classification problem (Gaussian blobs, one per class) and
// splits it between agents. This is the "dummy data" used to validate the framework.

#include "core/Config.hpp"
#include "data/Dataset.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace fl {

class DummyDataGenerator {
 public:
  DummyDataGenerator(const ModelConfig& model, const DataConfig& data, std::uint64_t seed)
      : model_(model), data_(data), rng_(seed) {
    // Class centres are spread out so the task is learnable but not trivial.
    std::normal_distribution<float> centre(0.0f, 1.5f);
    centres_.resize(static_cast<size_t>(model_.num_classes) * model_.input_dim);
    for (auto& v : centres_) v = centre(rng_);
  }

  FederatedData generate(int num_agents) {
    FederatedData out;
    Pool train = make_pool(data_.total_samples);
    Pool test = make_pool(data_.test_samples);
    out.test = to_dataset(test, all_indices(test.labels.size()));

    std::vector<std::vector<std::int64_t>> parts =
        (data_.partition == "dirichlet") ? partition_dirichlet(train, num_agents)
                                         : partition_iid(train, num_agents);
    for (const auto& idx : parts) out.clients.push_back(to_dataset(train, idx));
    return out;
  }

 private:
  struct Pool {
    std::vector<float> features;  // row-major [n, input_dim]
    std::vector<std::int64_t> labels;
  };

  Pool make_pool(int n) {
    Pool p;
    p.features.resize(static_cast<size_t>(n) * model_.input_dim);
    p.labels.resize(n);
    std::normal_distribution<float> noise(0.0f, static_cast<float>(data_.noise));
    for (int i = 0; i < n; ++i) {
      const int label = i % model_.num_classes;  // balanced classes
      p.labels[i] = label;
      for (int d = 0; d < model_.input_dim; ++d) {
        p.features[static_cast<size_t>(i) * model_.input_dim + d] =
            centres_[static_cast<size_t>(label) * model_.input_dim + d] + noise(rng_);
      }
    }
    return p;
  }

  static std::vector<std::int64_t> all_indices(size_t n) {
    std::vector<std::int64_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    return idx;
  }

  Dataset to_dataset(const Pool& p, const std::vector<std::int64_t>& idx) const {
    const std::int64_t n = static_cast<std::int64_t>(idx.size());
    std::vector<float> xs(static_cast<size_t>(n) * model_.input_dim);
    std::vector<std::int64_t> ys(n);
    for (std::int64_t i = 0; i < n; ++i) {
      const std::int64_t src = idx[i];
      std::copy_n(p.features.begin() + src * model_.input_dim, model_.input_dim,
                  xs.begin() + i * model_.input_dim);
      ys[i] = p.labels[src];
    }
    Dataset d;
    // clone() so the tensors own their memory (from_blob only wraps our vectors).
    d.x = torch::from_blob(xs.data(), {n, model_.input_dim}, torch::kFloat32).clone();
    d.y = torch::from_blob(ys.data(), {n}, torch::kInt64).clone();
    return d;
  }

  // IID: shuffle everything, then cut into equal pieces.
  std::vector<std::vector<std::int64_t>> partition_iid(const Pool& p, int num_agents) {
    auto idx = all_indices(p.labels.size());
    std::shuffle(idx.begin(), idx.end(), rng_);
    std::vector<std::vector<std::int64_t>> parts(num_agents);
    for (size_t i = 0; i < idx.size(); ++i) parts[i % num_agents].push_back(idx[i]);
    return parts;
  }

  // Non-IID: for every class, split its samples between agents using Dirichlet(alpha)
  // proportions. Small alpha means each agent sees only a few classes.
  std::vector<std::vector<std::int64_t>> partition_dirichlet(const Pool& p, int num_agents) {
    constexpr int kMaxTries = 200;
    for (int attempt = 0; attempt < kMaxTries; ++attempt) {
      std::vector<std::vector<std::int64_t>> parts(num_agents);
      for (int c = 0; c < model_.num_classes; ++c) {
        std::vector<std::int64_t> cls;
        for (size_t i = 0; i < p.labels.size(); ++i)
          if (p.labels[i] == c) cls.push_back(static_cast<std::int64_t>(i));
        std::shuffle(cls.begin(), cls.end(), rng_);

        // Dirichlet sample = normalised Gamma(alpha, 1) draws.
        std::gamma_distribution<double> gamma(data_.dirichlet_alpha, 1.0);
        std::vector<double> prop(num_agents);
        double sum = 0.0;
        for (auto& v : prop) {
          v = gamma(rng_);
          sum += v;
        }
        double cum = 0.0;
        size_t start = 0;
        for (int a = 0; a < num_agents; ++a) {
          cum += prop[a] / sum;
          size_t end = (a == num_agents - 1) ? cls.size()
                                             : static_cast<size_t>(cum * static_cast<double>(cls.size()));
          end = std::min(std::max(end, start), cls.size());
          parts[a].insert(parts[a].end(), cls.begin() + start, cls.begin() + end);
          start = end;
        }
      }
      const bool ok = std::all_of(parts.begin(), parts.end(), [&](const auto& v) {
        return static_cast<int>(v.size()) >= data_.min_samples_per_agent;
      });
      if (ok) return parts;
    }
    throw std::runtime_error(
        "Dirichlet partition: could not give every agent min_samples_per_agent samples. "
        "Increase data.total_samples or dirichlet_alpha, or lower min_samples_per_agent.");
  }

  ModelConfig model_;
  DataConfig data_;
  std::mt19937_64 rng_;
  std::vector<float> centres_;
};

}  // namespace fl
