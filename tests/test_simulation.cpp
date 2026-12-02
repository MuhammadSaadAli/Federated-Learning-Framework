// End-to-end tests: run the full simulation (threads, messages, aggregation) on dummy data.

#include "TestHelpers.hpp"

#include "core/SimulationRunner.hpp"

#include <cmath>

using namespace fl;

// Small and fast base setup. Noise 2.0 keeps the task learnable but not trivial (about 95% reachable).
static SimConfig base_config() {
  SimConfig c;
  c.seed = 123;
  c.num_agents = 8;
  c.rounds = 15;
  c.local_epochs = 1;
  c.batch_size = 32;
  c.learning_rate = 0.05;
  c.data.total_samples = 2000;
  c.data.test_samples = 1000;
  c.data.noise = 2.0;
  return c;
}

// Checklist item 4: star topology with 1 server and 4 agent threads.
static void test_star_sync() {
  SimConfig c = base_config();
  c.topology = "star";
  c.mode = "sync";
  c.num_agents = 4;
  SimulationResult r = SimulationRunner(c).run();
  FL_CHECK(static_cast<int>(r.metrics.size()) == c.rounds);
  FL_CHECK(r.metrics.back().test_loss < r.metrics.front().test_loss);
  FL_CHECK(r.metrics.back().test_acc > 0.85);
  FL_CHECK(std::isnan(r.metrics.back().consensus));  // star has no consensus metric
  // Per round: k downloads + k uploads, plus one Stop per agent at the end.
  FL_CHECK(r.comm.messages == static_cast<std::size_t>(c.rounds * c.num_agents * 2 + c.num_agents));
}

static void test_star_sync_partial_noniid() {
  SimConfig c = base_config();
  c.num_agents = 10;
  c.participation_fraction = 0.5;
  c.data.partition = "dirichlet";
  c.data.dirichlet_alpha = 0.5;
  c.rounds = 25;
  SimulationResult r = SimulationRunner(c).run();
  FL_CHECK(static_cast<int>(r.metrics.size()) == c.rounds);
  FL_CHECK(r.metrics.back().test_loss < r.metrics.front().test_loss);
  FL_CHECK(r.metrics.back().test_acc > 0.8);
  // 5 of 10 agents per round: 5 down + 5 up, plus 10 Stop messages.
  FL_CHECK(r.comm.messages == static_cast<std::size_t>(c.rounds * 5 * 2 + c.num_agents));
}

// Same seed must give exactly the same final model, even with threads.
static void test_determinism() {
  SimConfig c = base_config();
  c.rounds = 5;
  SimulationResult a = SimulationRunner(c).run();
  SimulationResult b = SimulationRunner(c).run();
  FL_CHECK(torch::equal(a.final_params, b.final_params));

  c.topology = "p2p";
  SimulationResult p1 = SimulationRunner(c).run();
  SimulationResult p2 = SimulationRunner(c).run();
  FL_CHECK(torch::equal(p1.final_params, p2.final_params));

  c.seed = 124;
  SimulationResult other = SimulationRunner(c).run();
  FL_CHECK(!torch::equal(other.final_params, p1.final_params));
}

static void test_star_async() {
  SimConfig c = base_config();
  c.mode = "async";
  c.max_delay_ms = 2;  // agents with different speeds => stale updates
  c.rounds = 10;
  SimulationResult r = SimulationRunner(c).run();
  FL_CHECK(static_cast<int>(r.metrics.size()) == c.rounds);
  FL_CHECK(r.metrics.back().test_loss < r.metrics.front().test_loss);
  FL_CHECK(r.metrics.back().test_acc > 0.85);
}

static void test_p2p_ring_sync() {
  SimConfig c = base_config();
  c.topology = "p2p";
  c.mode = "sync";
  c.p2p_graph = "ring";
  SimulationResult r = SimulationRunner(c).run();
  FL_CHECK(static_cast<int>(r.metrics.size()) == c.rounds);
  FL_CHECK(r.metrics.back().test_acc > 0.85);
  FL_CHECK(std::isfinite(r.metrics.back().consensus));
  // Ring, 8 agents, 2 neighbours each: 16 messages per round and no Stop messages.
  FL_CHECK(r.comm.messages == static_cast<std::size_t>(c.rounds * 8 * 2));
}

// Checklist item 5 (mesh): with no training, one round of full averaging must make all agents identical.
static void test_p2p_mesh_consensus() {
  SimConfig c = base_config();
  c.topology = "p2p";
  c.mode = "sync";
  c.p2p_graph = "mesh";
  c.local_epochs = 0;
  c.p2p_same_init = false;  // start from different models so consensus is a real test
  c.rounds = 3;
  SimulationResult r = SimulationRunner(c).run();
  FL_CHECK(r.metrics.front().consensus < 1e-5);
}

// Checklist item 5 (ring): pure gossip on a ring must pull the agents together over time.
static void test_p2p_ring_consensus() {
  SimConfig c = base_config();
  c.topology = "p2p";
  c.mode = "sync";
  c.p2p_graph = "ring";
  c.local_epochs = 0;
  c.p2p_same_init = false;
  c.rounds = 40;
  SimulationResult r = SimulationRunner(c).run();
  const double first = r.metrics.front().consensus;
  const double last = r.metrics.back().consensus;
  FL_CHECK(first > 1e-3);  // agents really did start apart
  FL_CHECK(last < 0.01 * first);
}

static void test_p2p_async() {
  SimConfig c = base_config();
  c.topology = "p2p";
  c.mode = "async";
  c.max_delay_ms = 2;
  c.rounds = 20;
  SimulationResult r = SimulationRunner(c).run();
  FL_CHECK(static_cast<int>(r.metrics.size()) == c.rounds);
  FL_CHECK(r.metrics.back().test_acc > 0.85);
}

static void test_errors() {
  SimConfig c = base_config();
  c.algorithm = "feddyn";
  FL_CHECK_THROWS(SimulationRunner(c).run());

  SimConfig bad = base_config();
  bad.topology = "tree";
  FL_CHECK_THROWS(SimulationRunner{bad});
}

int main() {
  testing_lite::run("star_sync_4_agents", test_star_sync);
  testing_lite::run("star_sync_partial_noniid", test_star_sync_partial_noniid);
  testing_lite::run("determinism", test_determinism);
  testing_lite::run("star_async", test_star_async);
  testing_lite::run("p2p_ring_sync", test_p2p_ring_sync);
  testing_lite::run("p2p_mesh_consensus", test_p2p_mesh_consensus);
  testing_lite::run("p2p_ring_consensus", test_p2p_ring_consensus);
  testing_lite::run("p2p_async", test_p2p_async);
  testing_lite::run("error_handling", test_errors);
  return testing_lite::finish();
}
