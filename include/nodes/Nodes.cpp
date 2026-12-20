#include "nodes/Nodes.hpp"
#include "aggregation/FedAvgAggregator.hpp"
#include "data/Dataset.hpp"
#include "models/AlexNet.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <random>

namespace {
int channels(const Config& c) { return c.dataset == "mnist" ? 1 : 3; }

// Same seed everywhere, so every node starts from identical weights
AlexNet makeModel(const Config& c) {
    torch::manual_seed(c.seed);
    return AlexNet(channels(c));
}

// Writes results/node_<id>.csv, which the plot script reads
class Logger {
public:
    Logger(const Config& c, int id) : id_(id), start_(std::chrono::steady_clock::now()) {
        std::filesystem::create_directories(c.output_dir);
        file_.open(c.output_dir + "/node_" + std::to_string(id) + ".csv");
        file_ << "round,loss,accuracy,seconds\n";
    }
    void evaluate(AlexNet& model, const Dataset& test, int round) {
        torch::NoGradGuard guard;
        model->eval();
        double loss = 0;
        long correct = 0;
        for (long i = 0; i < test.size(); i += 256) {
            const long end = std::min(i + 256, test.size());
            auto out = model->forward(test.x.slice(0, i, end));
            auto y = test.y.slice(0, i, end);
            loss += torch::nn::functional::cross_entropy(out, y).item<double>() * (end - i);
            correct += out.argmax(1).eq(y).sum().item<long>();
        }
        const double acc = static_cast<double>(correct) / test.size();
        loss /= test.size();
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
        file_ << round << ',' << loss << ',' << acc << ',' << secs << std::endl;
        std::cout << "[node " << id_ << "] round " << round << " loss " << loss
                  << " acc " << acc << std::endl;
    }
private:
    int id_;
    std::chrono::steady_clock::time_point start_;
    std::ofstream file_;
};

void trainLocal(AlexNet& model, const Dataset& data, const Config& c) {
    if (data.size() == 0) return;
    model->train();
    torch::optim::SGD opt(model->parameters(), torch::optim::SGDOptions(c.lr).momentum(0.9));
    for (int e = 0; e < c.local_epochs; ++e) {
        auto perm = torch::randperm(data.size(), torch::kInt64);
        for (long i = 0; i < data.size(); i += c.batch_size) {
            auto idx = perm.slice(0, i, std::min<long>(i + c.batch_size, data.size()));
            opt.zero_grad();
            auto loss = torch::nn::functional::cross_entropy(
                model->forward(data.x.index_select(0, idx)), data.y.index_select(0, idx));
            loss.backward();
            torch::nn::utils::clip_grad_norm_(model->parameters(), 5.0);  // stops divergence
            opt.step();
        }
    }
}

// Older updates get less influence
double staleWeight(const Config& c, int staleness) {
    return c.async_alpha / (1.0 + std::max(0, staleness));
}
}  // namespace

void runServer(const Config& c, ICommunicator& comm) {
    auto model = makeModel(c);
    const auto test = loadDataset(c.dataset, c.data_dir, false, c.test_limit);
    Logger log(c, 0);
    log.evaluate(model, test, 0);

    std::vector<int> clients(c.num_clients);
    std::iota(clients.begin(), clients.end(), 1);
    auto current = [&](int round) { return Message{MsgType::Model, 0, round, 0, getWeights(model)}; };

    if (c.mode == "sync") {
        std::mt19937 rng(c.seed);
        FedAvgAggregator fedavg;
        const int picked = std::max(1, static_cast<int>(std::round(c.fraction * c.num_clients)));
        for (int r = 1; r <= c.rounds; ++r) {
            std::shuffle(clients.begin(), clients.end(), rng);
            const auto msg = current(r);
            for (int i = 0; i < picked; ++i)
                if (!comm.send(clients[i], msg)) throw std::runtime_error("Client unreachable");
            std::vector<Message> updates;
            while (static_cast<int>(updates.size()) < picked) updates.push_back(comm.receive());
            setWeights(model, fedavg.aggregate(updates));  // barrier passed
            log.evaluate(model, test, r);
        }
    } else {
        int version = 0;
        for (int id : clients) comm.send(id, current(version));
        const int total = c.rounds * c.num_clients;
        while (version < total) {
            Message u = comm.receive();
            const double a = staleWeight(c, version - u.round);
            setWeights(model, mix(getWeights(model), u.weights, a));
            ++version;
            if (version % c.num_clients == 0) log.evaluate(model, test, version / c.num_clients);
            if (version < total) comm.send(u.sender, current(version));
        }
    }
    for (int id : clients) comm.send(id, Message{MsgType::Stop, 0, 0, 0, {}});
}

void runClient(const Config& c, ICommunicator& comm, int id) {
    auto model = makeModel(c);
    const auto data = partition(loadDataset(c.dataset, c.data_dir, true, c.train_limit),
                                id - 1, c.num_clients, c.iid, c.dirichlet_alpha, c.seed);
    while (true) {
        Message m = comm.receive();
        if (m.type == MsgType::Stop) break;
        setWeights(model, m.weights);
        trainLocal(model, data, c);
        // In async mode the server may already be done, so a failed send is fine
        comm.send(0, Message{MsgType::Model, id, m.round, data.size(), getWeights(model)});
    }
}

void runPeer(const Config& c, ICommunicator& comm, int id) {
    auto model = makeModel(c);
    const auto data = partition(loadDataset(c.dataset, c.data_dir, true, c.train_limit),
                                id, c.num_clients, c.iid, c.dirichlet_alpha, c.seed);
    const auto test = loadDataset(c.dataset, c.data_dir, false, c.test_limit);
    Logger log(c, id);
    log.evaluate(model, test, 0);

    std::set<int> neighbors;
    for (int j = 0; j < c.num_clients; ++j) {
        const int d = std::abs(j - id);
        if (j != id && (c.p2p_graph == "mesh" || d == 1 || d == c.num_clients - 1)) neighbors.insert(j);
    }

    FedAvgAggregator fedavg;
    std::map<int, std::vector<Message>> pending;  // messages from peers that are ahead
    for (int r = 1; r <= c.rounds; ++r) {
        trainLocal(model, data, c);
        Message mine{MsgType::Model, id, r, data.size(), getWeights(model)};
        for (int n : neighbors) {
            const bool ok = comm.send(n, mine);
            if (!ok && c.mode == "sync") throw std::runtime_error("Peer unreachable");
        }
        if (c.mode == "sync") {
            while (pending[r].size() < neighbors.size()) {
                Message m = comm.receive();
                pending[m.round].push_back(std::move(m));
            }
            auto updates = pending[r];
            updates.push_back(mine);
            setWeights(model, fedavg.aggregate(updates));
            pending.erase(r);
        } else {
            Message m;
            while (comm.tryReceive(m))  // merge whatever has arrived, never wait
                setWeights(model, mix(getWeights(model), m.weights, staleWeight(c, r - m.round)));
        }
        log.evaluate(model, test, r);
    }
}
