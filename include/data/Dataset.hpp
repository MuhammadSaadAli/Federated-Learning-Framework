#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <vector>

namespace fl {

struct Dataset {
  torch::Tensor x;  // [n, input_dim] float
  torch::Tensor y;  // [n] int64 class labels
  std::int64_t size() const { return x.defined() ? x.size(0) : 0; }
};

struct FederatedData {
  std::vector<Dataset> clients;  // one dataset per agent (horizontal partition)
  Dataset test;                  // global test set
};

}  // namespace fl
