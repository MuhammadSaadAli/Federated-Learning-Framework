#include "data/Dataset.hpp"
#include <fstream>
#include <random>
#include <algorithm>
#include <numeric>

namespace F = torch::nn::functional;

static std::vector<uint8_t> readFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Missing " + path + " (run scripts/download_data.py)");
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

static Dataset loadMnist(const std::string& dir, bool train) {
    const std::string p = dir + "/mnist/" + (train ? "train" : "t10k");
    auto img = readFile(p + "-images-idx3-ubyte");
    auto lab = readFile(p + "-labels-idx1-ubyte");
    const long n = static_cast<long>(lab.size()) - 8;  // 8 byte label header
    auto x = torch::from_blob(img.data() + 16, {n, 1, 28, 28}, torch::kUInt8)
                 .to(torch::kFloat32).div(255.0);
    // Pad 28x28 to 32x32 so MNIST and CIFAR-10 share one network shape
    x = F::pad(x, F::PadFuncOptions({2, 2, 2, 2}));
    auto y = torch::from_blob(lab.data() + 8, {n}, torch::kUInt8).to(torch::kInt64);
    return {(x - 0.13) / 0.31, y};
}

static Dataset loadCifar(const std::string& dir, bool train) {
    std::vector<std::string> files;
    if (train) for (int i = 1; i <= 5; ++i) files.push_back("data_batch_" + std::to_string(i) + ".bin");
    else files.push_back("test_batch.bin");

    std::vector<torch::Tensor> xs, ys;
    for (const auto& name : files) {
        auto raw = readFile(dir + "/cifar-10-batches-bin/" + name);
        const long n = static_cast<long>(raw.size()) / 3073;  // 1 label byte + 3072 pixels
        auto t = torch::from_blob(raw.data(), {n, 3073}, torch::kUInt8);
        ys.push_back(t.select(1, 0).to(torch::kInt64));
        xs.push_back(t.slice(1, 1).reshape({n, 3, 32, 32}).to(torch::kFloat32).div(255.0));
    }
    return {(torch::cat(xs) - 0.5) / 0.25, torch::cat(ys)};
}

Dataset Dataset::subset(const torch::Tensor& idx) const {
    return {x.index_select(0, idx), y.index_select(0, idx)};
}

Dataset loadDataset(const std::string& name, const std::string& dir, bool train, long limit) {
    if (name != "mnist" && name != "cifar10") throw std::runtime_error("Unknown dataset: " + name);
    Dataset d = name == "mnist" ? loadMnist(dir, train) : loadCifar(dir, train);
    if (limit > 0 && limit < d.size()) d = {d.x.slice(0, 0, limit).clone(), d.y.slice(0, 0, limit).clone()};
    return d;
}

Dataset partition(const Dataset& d, int client, int num_clients, bool iid, double alpha, int seed) {
    std::mt19937 rng(seed);
    std::vector<int64_t> order(d.size());
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);

    std::vector<int64_t> mine;
    if (iid) {
        for (size_t i = client; i < order.size(); i += num_clients) mine.push_back(order[i]);
    } else {
        // Non-IID: each class is split with Dirichlet(alpha) proportions
        std::gamma_distribution<double> gamma(alpha, 1.0);
        auto labels = d.y.accessor<int64_t, 1>();
        for (int cls = 0; cls < 10; ++cls) {
            std::vector<double> share(num_clients);
            for (auto& s : share) s = gamma(rng);
            const double total = std::accumulate(share.begin(), share.end(), 0.0);
            std::vector<int64_t> members;
            for (auto i : order) if (labels[i] == cls) members.push_back(i);
            const double before = std::accumulate(share.begin(), share.begin() + client, 0.0);
            const size_t from = static_cast<size_t>(before / total * members.size());
            const size_t to = client == num_clients - 1
                ? members.size()
                : static_cast<size_t>((before + share[client]) / total * members.size());
            mine.insert(mine.end(), members.begin() + from, members.begin() + to);
        }
    }
    return d.subset(torch::tensor(mine, torch::kInt64));
}
