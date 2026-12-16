#pragma once
// Small 2-layer MLP plus helpers that move parameters in and out as ONE flat tensor.
// Declarations only. The code is in src/models/DummyMLP.cpp.
// Instead of this model we will use alexnet, And for data we will use MNIST or cifar10 instead of data Generator
// The agent should be network based on local host
#include "core/Config.hpp"
#include "data/Dataset.hpp"

#include <torch/torch.h>

#include <cstdint>

namespace fl {

struct DummyMLPImpl : torch::nn::Module {
  explicit DummyMLPImpl(const ModelConfig& cfg);

  torch::Tensor forward(torch::Tensor x);

  // Copy of all parameters as one 1-D tensor.
  torch::Tensor flat_params();

  // Copy values from a flat tensor into the parameters.
  void load_flat(const torch::Tensor& flat);

  std::int64_t num_params();

  torch::nn::Linear fc1{nullptr}, fc2{nullptr};
};
TORCH_MODULE(DummyMLP);

struct EvalResult {
  double loss = 0.0;
  double acc = 0.0;
};

// Evaluate a flat parameter vector on a dataset. Uses the given model object as scratch space.
EvalResult evaluate(DummyMLP& model, const torch::Tensor& params, const Dataset& data);

}  // namespace fl