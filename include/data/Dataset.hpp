#pragma once
#include "core/Types.hpp"

struct Dataset {
    torch::Tensor x;  // [N, C, 32, 32], float
    torch::Tensor y;  // [N], int64
    long size() const { return y.defined() ? y.size(0) : 0; }
    Dataset subset(const torch::Tensor& idx) const;
};

// name is "mnist" or "cifar10"; limit <= 0 means use everything
Dataset loadDataset(const std::string& name, const std::string& dir, bool train, long limit);

// Splits the data across clients. Every process uses the same seed, so all agree on the split
Dataset partition(const Dataset& d, int client, int num_clients, bool iid, double alpha, int seed);
