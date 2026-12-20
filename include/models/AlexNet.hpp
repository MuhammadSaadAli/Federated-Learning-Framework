#pragma once
#include "core/Types.hpp"

// AlexNet resized for 32x32 images (the original 224x224 one is far too slow on CPU)
struct AlexNetImpl : torch::nn::Module {
    AlexNetImpl(int in_channels, int num_classes = 10);
    torch::Tensor forward(torch::Tensor x);
    torch::nn::Sequential features{nullptr}, classifier{nullptr};
};
TORCH_MODULE(AlexNet);

Weights getWeights(AlexNet& model);
void setWeights(AlexNet& model, const Weights& w);
