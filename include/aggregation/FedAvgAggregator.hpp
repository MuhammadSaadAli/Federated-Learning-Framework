#pragma once
// Declarations only. The code is in src/aggregation/FedAvgAggregator.cpp.

#include "aggregation/IAggregator.hpp"
#include "core/Config.hpp"

#include <string>
#include <vector>

namespace fl {

// FedAvg: weighted average, weight = n_k / sum(n).
// Async version: a staleness-discounted mix (polynomial decay, like FedAsync):
//   alpha_eff = alpha / (1 + staleness)^exponent
//   new = (1 - alpha_eff) * current + alpha_eff * incoming
class FedAvgAggregator : public IAggregator {
 public:
  explicit FedAvgAggregator(AsyncConfig async_cfg = {});

  std::string name() const override;

  static std::vector<double> weights(const std::vector<Contribution>& contributions);

  torch::Tensor aggregate(const torch::Tensor& current,
                          const std::vector<Contribution>& contributions) override;

  torch::Tensor merge_async(const torch::Tensor& current, const Contribution& c) override;

  double async_weight(int staleness) const;

 private:
  AsyncConfig async_;
};

}  // namespace fl