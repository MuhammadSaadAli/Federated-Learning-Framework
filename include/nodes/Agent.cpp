#include "nodes/Agent.hpp"

#include <algorithm>
#include <chrono>
#include <map>
#include <numeric>
#include <thread>

namespace fl {

Agent::Agent(int id, Dataset data, const SimConfig& cfg)
    : id_(id),
      data_(std::move(data)),
      model_(cfg.model),
      epochs_(cfg.local_epochs),
      batch_size_(cfg.batch_size),
      lr_(cfg.learning_rate),
      // Agents get different speeds (1x, 2x, 3x) so async runs really have stale updates.
      max_delay_ms_(cfg.max_delay_ms * (1 + id % 3)),
      rng_(cfg.seed * 1000003ULL + static_cast<std::uint64_t>(id) + 1ULL) {}

torch::Tensor Agent::train(const torch::Tensor& start) {
  simulate_compute_time();
  model_->load_flat(start);
  if (epochs_ > 0) {
    torch::optim::SGD opt(model_->parameters(), torch::optim::SGDOptions(lr_));
    const std::int64_t n = data_.size();
    std::vector<std::int64_t> order(static_cast<size_t>(n));
    for (int e = 0; e < epochs_; ++e) {
      // Our own RNG for shuffling: results do not depend on how threads interleave.
      std::iota(order.begin(), order.end(), 0);
      std::shuffle(order.begin(), order.end(), rng_);
      for (std::int64_t b = 0; b < n; b += batch_size_) {
        const std::int64_t end = std::min<std::int64_t>(n, b + batch_size_);
        auto idx = torch::tensor(std::vector<std::int64_t>(order.begin() + b, order.begin() + end));
        auto x = data_.x.index_select(0, idx);
        auto y = data_.y.index_select(0, idx);
        opt.zero_grad();
        auto loss = torch::nn::functional::cross_entropy(model_->forward(x), y);
        loss.backward();
        opt.step();
      }
    }
  }
  return model_->flat_params();
}

void Agent::run_star(ICommunicator& comm) {
  Message in;
  while (true) {
    if (!comm.receive(id_, in, std::chrono::milliseconds(100))) {
      if (comm.is_shutdown()) return;
      continue;
    }
    if (in.type == MsgType::Stop) return;
    if (in.type != MsgType::GlobalModel) continue;

    Message out;
    out.type = MsgType::LocalUpdate;
    out.sender = id_;
    out.receiver = kServerId;
    out.round = in.round;      // echo, so the server can match the update to its round
    out.version = in.version;  // echo, so the server can compute staleness
    out.num_samples = num_samples();
    out.params = train(in.params);
    comm.send(std::move(out));
  }
}

void Agent::run_p2p_sync(ICommunicator& comm, const P2PContext& ctx, torch::Tensor params) {
  std::map<int, std::vector<Message>> pending;  // round -> messages (a fast neighbour can be 1 round ahead)
  for (int r = 0; r < ctx.rounds; ++r) {
    params = train(params);
    broadcast(comm, ctx, params, r);

    while (pending[r].size() < ctx.neighbors.size()) {
      Message m;
      if (!comm.receive(id_, m, std::chrono::milliseconds(100))) {
        if (comm.is_shutdown()) return;
        continue;
      }
      if (m.type == MsgType::PeerModel) pending[m.round].push_back(std::move(m));
    }

    std::vector<Contribution> cs;
    cs.push_back({params, num_samples(), 0, id_});
    for (auto& m : pending[r]) cs.push_back({m.params, m.num_samples, 0, m.sender});
    // Fixed order => the same float result in every run.
    std::sort(cs.begin(), cs.end(),
              [](const Contribution& a, const Contribution& b) { return a.sender < b.sender; });
    params = ctx.aggregator->aggregate(params, cs);
    pending.erase(r);
    if (ctx.report) ctx.report(id_, r, params);
  }
}

void Agent::run_p2p_async(ICommunicator& comm, const P2PContext& ctx, torch::Tensor params) {
  for (int it = 0; it < ctx.rounds; ++it) {
    Message m;
    while (comm.try_receive(id_, m)) {
      if (m.type != MsgType::PeerModel) continue;
      const int staleness = std::max(0, it - m.version);  // how far the sender is behind us
      params = ctx.aggregator->merge_async(params, {m.params, m.num_samples, staleness, m.sender});
    }
    params = train(params);
    broadcast(comm, ctx, params, it);
    if (ctx.report) ctx.report(id_, it, params);
  }
}

void Agent::broadcast(ICommunicator& comm, const P2PContext& ctx, const torch::Tensor& params,
                      int round) {
  for (int nb : ctx.neighbors) {
    Message out;
    out.type = MsgType::PeerModel;
    out.sender = id_;
    out.receiver = nb;
    out.round = round;
    out.version = round;
    out.num_samples = num_samples();
    out.params = params;  // the communicator makes the deep copy
    comm.send(std::move(out));
  }
}

void Agent::simulate_compute_time() {
  if (max_delay_ms_ <= 0) return;
  std::uniform_int_distribution<int> d(0, max_delay_ms_);
  std::this_thread::sleep_for(std::chrono::milliseconds(d(rng_)));
}

}  // namespace fl