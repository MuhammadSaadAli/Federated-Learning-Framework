#pragma once
// Interface for aggregation algorithms. To add FedDyn, FedAdam or SCAFFOLD:
// implement this interface and register it in AggregatorFactory.hpp.

#include "core/Types.hpp"

#include <string>
#include <vector>

namespace fl {

class IAggregator {
 public:
  virtual ~IAggregator() = default;
  virtual std::string name() const = 0;

  // Synchronous step: combine several models into a new one.
  // `current` is the model before this step (server model, or the agent's own model in P2P).
  virtual torch::Tensor aggregate(const torch::Tensor& current,
                                  const std::vector<Contribution>& contributions) = 0;

  // Asynchronous step: merge ONE incoming model into `current`.
  // contribution.staleness tells how many versions old the incoming model is.
  virtual torch::Tensor merge_async(const torch::Tensor& current,
                                    const Contribution& contribution) = 0;
};

}  // namespace fl
