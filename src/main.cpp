// Usage: fl_sim <config.json> <node_id>
#include "nodes/Nodes.hpp"
#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>

static Config loadConfig(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open " + path);
    const auto j = nlohmann::json::parse(f);
    Config c;
    c.dataset = j.value("dataset", "mnist");
    c.data_dir = j.value("data_dir", "data");
    c.topology = j.value("topology", "star");
    c.mode = j.value("mode", "sync");
    c.p2p_graph = j.value("p2p_graph", "ring");
    c.output_dir = j.value("output_dir", "results");
    c.num_clients = j.value("num_clients", 4);
    c.rounds = j.value("rounds", 5);
    c.local_epochs = j.value("local_epochs", 1);
    c.batch_size = j.value("batch_size", 64);
    c.base_port = j.value("base_port", 5000);
    c.seed = j.value("seed", 42);
    c.fraction = j.value("fraction", 1.0);
    c.lr = j.value("lr", 0.02);
    c.iid = j.value("iid", true);
    c.dirichlet_alpha = j.value("dirichlet_alpha", 0.5);
    c.async_alpha = j.value("async_alpha", 0.6);
    c.train_limit = j.value("train_limit", 8000L);
    c.test_limit = j.value("test_limit", 2000L);
    return c;
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: fl_sim <config.json> <node_id>\n";
        return 1;
    }
    try {
        const Config cfg = loadConfig(argv[1]);
        const int id = std::stoi(argv[2]);
        torch::set_num_threads(1);  // many processes share one CPU
        TcpCommunicator comm(id, cfg.base_port);
        if (cfg.topology == "p2p") runPeer(cfg, comm, id);
        else if (id == 0) runServer(cfg, comm);
        else runClient(cfg, comm, id);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
