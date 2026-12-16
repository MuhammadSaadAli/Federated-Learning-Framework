#include "models/DummyMLP.hpp"

#include <vector>

namespace fl {

DummyMLPImpl::DummyMLPImpl(const ModelConfig& cfg) {
  fc1 = register_module("fc1", torch::nn::Linear(cfg.input_dim, cfg.hidden_dim));
  fc2 = register_module("fc2", torch::nn::Linear(cfg.hidden_dim, cfg.num_classes));
}

torch::Tensor DummyMLPImpl::forward(torch::Tensor x) { return fc2(torch::relu(fc1(x))); }

torch::Tensor DummyMLPImpl::flat_params() {
  torch::NoGradGuard no_grad;
  std::vector<torch::Tensor> parts;
  for (const auto& p : parameters()) parts.push_back(p.reshape({-1}));
  return torch::cat(parts).clone();
}

// We copy (not alias) on purpose, so a tensor that came from a message is never
// shared between threads.
void DummyMLPImpl::load_flat(const torch::Tensor& flat) {
  torch::NoGradGuard no_grad;
  std::int64_t offset = 0;
  for (auto& p : parameters()) {
    const std::int64_t n = p.numel();
    p.copy_(flat.slice(0, offset, offset + n).view_as(p));
    offset += n;
  }
  TORCH_CHECK(offset == flat.numel(), "load_flat: parameter vector has the wrong size");
}

std::int64_t DummyMLPImpl::num_params() {
  std::int64_t n = 0;
  for (const auto& p : parameters()) n += p.numel();
  return n;
}

EvalResult evaluate(DummyMLP& model, const torch::Tensor& params, const Dataset& data) {
  torch::NoGradGuard no_grad;
  model->load_flat(params);
  auto logits = model->forward(data.x);
  EvalResult r;
  r.loss = torch::nn::functional::cross_entropy(logits, data.y).item<double>();
  r.acc = logits.argmax(1).eq(data.y).to(torch::kFloat32).mean().item<double>();
  return r;
}

}  // namespace fl