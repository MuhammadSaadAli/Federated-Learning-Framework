#pragma once
// Small 2-layer MLP plus helpers that move parameters in and out as ONE flat tensor.

#include "core/Config.hpp"
#include "data/Dataset.hpp"

#include <torch/torch.h>

#include <cstdint>

namespace fl {

struct DummyMLPImpl : torch::nn::Module {
  explicit DummyMLPImpl(const ModelConfig& cfg) {
    fc1 = register_module("fc1", torch::nn::Linear(cfg.input_dim, cfg.hidden_dim));
    fc2 = register_module("fc2", torch::nn::Linear(cfg.hidden_dim, cfg.num_classes));
  }

  torch::Tensor forward(torch::Tensor x) { return fc2(torch::relu(fc1(x))); }

  // Copy of all parameters as one 1-D tensor.
  torch::Tensor flat_params() {
    torch::NoGradGuard no_grad;
    std::vector<torch::Tensor> parts;
    for (const auto& p : parameters()) parts.push_back(p.reshape({-1}));
    return torch::cat(parts).clone();
  }

  // Copy values from a flat tensor into the parameters. We copy (not alias) on
  // purpose, so a tensor that came from a message is never shared between threads.
  void load_flat(const torch::Tensor& flat) {
    torch::NoGradGuard no_grad;
    std::int64_t offset = 0;
    for (auto& p : parameters()) {
      const std::int64_t n = p.numel();
      p.copy_(flat.slice(0, offset, offset + n).view_as(p));
      offset += n;
    }
    TORCH_CHECK(offset == flat.numel(), "load_flat: parameter vector has the wrong size");
  }

  std::int64_t num_params() {
    std::int64_t n = 0;
    for (const auto& p : parameters()) n += p.numel();
    return n;
  }

  torch::nn::Linear fc1{nullptr}, fc2{nullptr};
};
TORCH_MODULE(DummyMLP);

struct EvalResult {
  double loss = 0.0;
  double acc = 0.0;
};

// Evaluate a flat parameter vector on a dataset. Uses the given model object as scratch space.
inline EvalResult evaluate(DummyMLP& model, const torch::Tensor& params, const Dataset& data) {
  torch::NoGradGuard no_grad;
  model->load_flat(params);
  auto logits = model->forward(data.x);
  EvalResult r;
  r.loss = torch::nn::functional::cross_entropy(logits, data.y).item<double>();
  r.acc = logits.argmax(1).eq(data.y).to(torch::kFloat32).mean().item<double>();
  return r;
}

}  // namespace fl
