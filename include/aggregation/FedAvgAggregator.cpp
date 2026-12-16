#include "aggregation/FedAvgAggregator.hpp"

#include <cmath>
#include <stdexcept>

namespace fl {

FedAvgAggregator::FedAvgAggregator(AsyncConfig async_cfg) : async_(async_cfg) {}

std::string FedAvgAggregator::name() const { return "fedavg"; }

std::vector<double> FedAvgAggregator::weights(const std::vector<Contribution>& contributions) {
  double total = 0.0;
  for (const auto& c : contributions) total += static_cast<double>(c.num_samples);
  if (total <= 0.0) throw std::invalid_argument("FedAvg: total number of samples is zero");
  std::vector<double> w;
  w.reserve(contributions.size());
  for (const auto& c : contributions) w.push_back(static_cast<double>(c.num_samples) / total);
  return w;
}

torch::Tensor FedAvgAggregator::aggregate(const torch::Tensor& current,
                                          const std::vector<Contribution>& contributions) {
  if (contributions.empty()) return current.clone();  // nothing to merge, keep the model
  const auto w = weights(contributions);
  torch::NoGradGuard no_grad;
  torch::Tensor result = torch::zeros_like(contributions.front().params);
  for (size_t i = 0; i < contributions.size(); ++i) result.add_(contributions[i].params, w[i]);
  return result;
}

torch::Tensor FedAvgAggregator::merge_async(const torch::Tensor& current, const Contribution& c) {
  const double a = async_weight(c.staleness);
  torch::NoGradGuard no_grad;
  return current * (1.0 - a) + c.params * a;
}

double FedAvgAggregator::async_weight(int staleness) const {
  const int s = staleness < 0 ? 0 : staleness;
  return async_.alpha / std::pow(1.0 + static_cast<double>(s), async_.staleness_exponent);
}

}  // namespace fl