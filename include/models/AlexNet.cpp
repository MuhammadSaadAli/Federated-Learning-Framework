#include "models/AlexNet.hpp"
namespace nn = torch::nn;

static nn::Conv2d conv(int in, int out) {
    return nn::Conv2d(nn::Conv2dOptions(in, out, 3).padding(1));
}
static nn::MaxPool2d pool() { return nn::MaxPool2d(nn::MaxPool2dOptions(2)); }

AlexNetImpl::AlexNetImpl(int in_channels, int num_classes) {
    // Same 5 conv + 3 linear layout as AlexNet; spatial size goes 32 -> 16 -> 8 -> 4
    features = register_module("features", nn::Sequential(
        conv(in_channels, 64), nn::ReLU(), pool(),
        conv(64, 192), nn::ReLU(), pool(),
        conv(192, 384), nn::ReLU(),
        conv(384, 256), nn::ReLU(),
        conv(256, 256), nn::ReLU(), pool()));
    classifier = register_module("classifier", nn::Sequential(
        nn::Dropout(0.5), nn::Linear(256 * 4 * 4, 1024), nn::ReLU(),
        nn::Dropout(0.5), nn::Linear(1024, 512), nn::ReLU(),
        nn::Linear(512, num_classes)));

    // He initialisation: without batch norm, the default init trains very slowly
    torch::NoGradGuard guard;
    for (auto& p : named_parameters()) {
        if (p.value().dim() > 1) nn::init::kaiming_normal_(p.value(), 0.0, torch::kFanIn, torch::kReLU);
        else p.value().zero_();
    }
}

torch::Tensor AlexNetImpl::forward(torch::Tensor x) {
    x = features->forward(x);
    return classifier->forward(x.flatten(1));
}

Weights getWeights(AlexNet& model) {
    Weights w;
    for (const auto& p : model->parameters()) w.push_back(p.detach().clone());
    return w;
}

void setWeights(AlexNet& model, const Weights& w) {
    torch::NoGradGuard guard;
    auto params = model->parameters();
    TORCH_CHECK(params.size() == w.size(), "weight count mismatch");
    for (size_t i = 0; i < w.size(); ++i) params[i].copy_(w[i]);
}
