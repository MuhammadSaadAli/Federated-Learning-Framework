#pragma once
#include <torch/torch.h>
#include <string>
#include <vector>

// Model weights as a flat list of tensors: easy to average and to send
using Weights = std::vector<torch::Tensor>;

struct Config {
    std::string dataset, data_dir, topology, mode, p2p_graph, output_dir;
    int num_clients, rounds, local_epochs, batch_size, base_port, seed;
    double fraction, lr, dirichlet_alpha, async_alpha;
    long train_limit, test_limit;
    bool iid;
};

enum class MsgType : int { Model = 0, Stop = 1 };

struct Message {
    MsgType type = MsgType::Model;
    int sender = 0;
    int round = 0;        // round number (sync) or model version (async)
    long samples = 0;     // used as the FedAvg weight
    Weights weights;
};
