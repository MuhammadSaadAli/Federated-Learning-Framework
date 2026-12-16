// Unit tests for the building blocks: aggregation, communication, model, data, config.

#include "TestHelpers.hpp"
#include "aggregation/FedAvgAggregator.hpp"
#include "aggregation/AggregatorFactory.hpp"
#include "communication/InMemoryCommunicator.hpp"
#include "core/Config.hpp"
#include "data/DummyDataGenerator.hpp"
#include "models/DummyMLP.hpp"

#include <algorithm>
#include <chrono>
#include <thread>

using namespace fl;

static Contribution make_contrib(float value, std::size_t n, int sender = 0) {
  return Contribution{torch::full({4}, value), n, 0, sender};
}

// Checklist item 2: n1 = 100, n2 = 300 must give weights 0.25 and 0.75.
static void test_fedavg_weights() {
  auto w = FedAvgAggregator::weights({make_contrib(1.f, 100), make_contrib(5.f, 300)});
  FL_CHECK(w.size() == 2);
  FL_CHECK_NEAR(w[0], 0.25, 1e-12);
  FL_CHECK_NEAR(w[1], 0.75, 1e-12);
}

static void test_fedavg_aggregate() {
  FedAvgAggregator agg;
  auto out = agg.aggregate(torch::zeros({4}), {make_contrib(1.f, 100), make_contrib(5.f, 300)});
  // 0.25 * 1 + 0.75 * 5 = 4
  FL_CHECK_NEAR(out[0].item<double>(), 4.0, 1e-6);
  FL_CHECK_NEAR(out[3].item<double>(), 4.0, 1e-6);

  // Equal sample counts = plain mean.
  auto mean = agg.aggregate(torch::zeros({4}), {make_contrib(2.f, 50), make_contrib(4.f, 50)});
  FL_CHECK_NEAR(mean[0].item<double>(), 3.0, 1e-6);

  // No contributions: keep the current model.
  auto kept = agg.aggregate(torch::full({4}, 7.f), {});
  FL_CHECK_NEAR(kept[0].item<double>(), 7.0, 1e-6);

  // All sample counts zero is a bug in the caller, so it must fail loudly.
  FL_CHECK_THROWS(agg.aggregate(torch::zeros({4}), {make_contrib(1.f, 0)}));
}

static void test_async_merge() {
  AsyncConfig cfg;
  cfg.alpha = 0.6;
  cfg.staleness_exponent = 0.5;
  FedAvgAggregator agg(cfg);

  FL_CHECK_NEAR(agg.async_weight(0), 0.6, 1e-12);
  FL_CHECK_NEAR(agg.async_weight(3), 0.3, 1e-12);  // 0.6 / sqrt(4)
  FL_CHECK(agg.async_weight(10) < agg.async_weight(1));  // older = smaller weight
  FL_CHECK_NEAR(agg.async_weight(-5), 0.6, 1e-12);       // negative staleness counts as fresh

  Contribution c{torch::ones({4}), 100, 3, 0};
  auto merged = agg.merge_async(torch::zeros({4}), c);
  FL_CHECK_NEAR(merged[0].item<double>(), 0.3, 1e-6);
}

static void test_factory() {
  SimConfig cfg;
  FL_CHECK(make_aggregator(cfg)->name() == "fedavg");
  cfg.algorithm = "feddyn";
  FL_CHECK_THROWS(make_aggregator(cfg));  // planned, not implemented yet
  cfg.algorithm = "nonsense";
  FL_CHECK_THROWS(make_aggregator(cfg));
}

static void test_communicator() {
  InMemoryCommunicator comm;
  comm.register_node(0);
  comm.register_node(1);

  // Round trip + deep copy.
  torch::Tensor t = torch::ones({3});
  Message m;
  m.type = MsgType::PeerModel;
  m.sender = 0;
  m.receiver = 1;
  m.params = t;
  comm.send(m);
  t.fill_(99.f);  // changing the sender's tensor must not change what was delivered
  Message got;
  FL_CHECK(comm.receive(1, got, std::chrono::milliseconds(100)));
  FL_CHECK(got.type == MsgType::PeerModel);
  FL_CHECK_NEAR(got.params[0].item<double>(), 1.0, 1e-9);

  // Empty mailbox: timeout and try_receive both say "nothing".
  FL_CHECK(!comm.receive(1, got, std::chrono::milliseconds(20)));
  FL_CHECK(!comm.try_receive(1, got));

  // Unknown node is an error.
  Message bad;
  bad.receiver = 42;
  FL_CHECK_THROWS(comm.send(bad));

  FL_CHECK(comm.stats().messages == 1);
  FL_CHECK(comm.stats().bytes == 3 * sizeof(float));

  // shutdown() must wake a thread that waits with a long timeout.
  bool returned = false;
  std::thread waiter([&] {
    Message x;
    returned = !comm.receive(0, x, std::chrono::seconds(30));
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  const auto t0 = std::chrono::steady_clock::now();
  comm.shutdown();
  waiter.join();
  FL_CHECK(returned);
  FL_CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2));
  FL_CHECK(comm.is_shutdown());
}

static void test_model_flat_roundtrip() {
  ModelConfig mc;
  DummyMLP a(mc), b(mc);
  auto pa = a->flat_params();
  FL_CHECK(pa.numel() == a->num_params());
  // 20*32 + 32 + 32*4 + 4
  FL_CHECK(pa.numel() == 20 * 32 + 32 + 32 * 4 + 4);

  b->load_flat(pa);
  FL_CHECK(torch::equal(b->flat_params(), pa));

  // The loaded model must not share memory with the source tensor.
  auto before = b->flat_params();
  pa.zero_();
  FL_CHECK(torch::equal(b->flat_params(), before));

  FL_CHECK_THROWS(b->load_flat(torch::zeros({5})));
}

static void test_data_partitions() {
  ModelConfig mc;
  DataConfig dc;
  dc.total_samples = 2000;
  dc.test_samples = 400;

  auto total = [](const FederatedData& d) {
    std::int64_t n = 0;
    for (const auto& c : d.clients) n += c.size();
    return n;
  };
  // Average share of the biggest class inside an agent (higher = more non-IID).
  auto skew = [&](const FederatedData& d) {
    double s = 0;
    for (const auto& c : d.clients) {
      auto counts = torch::bincount(c.y, {}, mc.num_classes).to(torch::kFloat32);
      s += (counts.max() / counts.sum()).item<double>();
    }
    return s / static_cast<double>(d.clients.size());
  };

  dc.partition = "iid";
  FederatedData iid = DummyDataGenerator(mc, dc, 1).generate(8);
  FL_CHECK(iid.clients.size() == 8);
  FL_CHECK(total(iid) == 2000);
  FL_CHECK(iid.test.size() == 400);
  FL_CHECK(iid.clients[0].x.size(1) == mc.input_dim);

  dc.partition = "dirichlet";
  dc.dirichlet_alpha = 0.1;
  FederatedData non_iid = DummyDataGenerator(mc, dc, 1).generate(8);
  FL_CHECK(total(non_iid) == 2000);
  for (const auto& c : non_iid.clients) FL_CHECK(c.size() >= dc.min_samples_per_agent);
  FL_CHECK(skew(non_iid) > skew(iid) + 0.1);

  // Same seed = same data.
  FederatedData again = DummyDataGenerator(mc, dc, 1).generate(8);
  FL_CHECK(torch::equal(again.clients[3].x, non_iid.clients[3].x));
  FederatedData other_seed = DummyDataGenerator(mc, dc, 2).generate(8);
  FL_CHECK(!torch::equal(other_seed.clients[3].x, non_iid.clients[3].x));
}

static void test_config() {
  SimConfig d = SimConfig::from_json(nlohmann::json::object());  // empty file = all defaults
  FL_CHECK(d.topology == "star");
  FL_CHECK(d.num_agents == 8);

  auto j = nlohmann::json::parse(R"({"topology":"p2p","mode":"async","num_agents":5,
                                     "data":{"partition":"dirichlet","dirichlet_alpha":0.2},
                                     "async":{"alpha":0.4}})");
  SimConfig c = SimConfig::from_json(j);
  FL_CHECK(c.topology == "p2p");
  FL_CHECK(c.mode == "async");
  FL_CHECK(c.num_agents == 5);
  FL_CHECK(c.data.partition == "dirichlet");
  FL_CHECK_NEAR(c.data.dirichlet_alpha, 0.2, 1e-12);
  FL_CHECK_NEAR(c.async_cfg.alpha, 0.4, 1e-12);

  FL_CHECK_THROWS(SimConfig::from_json(nlohmann::json::parse(R"({"topology":"ring"})")));
  FL_CHECK_THROWS(SimConfig::from_json(nlohmann::json::parse(R"({"num_agents":1})")));
  FL_CHECK_THROWS(SimConfig::from_json(nlohmann::json::parse(R"({"participation_fraction":0})")));
  FL_CHECK_THROWS(SimConfig::from_json(nlohmann::json::parse(R"({"data":{"total_samples":10}})")));
  FL_CHECK_THROWS(SimConfig::from_file("does/not/exist.json"));
}

int main() {
  torch::manual_seed(0);
  testing_lite::run("fedavg_weights", test_fedavg_weights);
  testing_lite::run("fedavg_aggregate", test_fedavg_aggregate);
  testing_lite::run("async_merge", test_async_merge);
  testing_lite::run("aggregator_factory", test_factory);
  testing_lite::run("in_memory_communicator", test_communicator);
  testing_lite::run("model_flat_roundtrip", test_model_flat_roundtrip);
  testing_lite::run("data_partitions", test_data_partitions);
  testing_lite::run("config", test_config);
  return testing_lite::finish();
}
