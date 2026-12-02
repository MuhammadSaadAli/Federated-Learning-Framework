#pragma once
// Shared small types. Model parameters always travel as ONE flat float tensor,
// so aggregators never need to know the model architecture.

#include <torch/torch.h>

#include <cmath>
#include <cstddef>
#include <limits>

namespace fl {

// The server uses this node id. Agents use 0..N-1.
constexpr int kServerId = -1;

enum class MsgType {
  GlobalModel,  // server -> agent: "train starting from this model"
  LocalUpdate,  // agent -> server: result of local training
  PeerModel,    // agent -> agent: model sent to a neighbour (P2P)
  Stop          // tells a node to leave its loop
};

struct Message {
  MsgType type = MsgType::Stop;
  int sender = 0;
  int receiver = 0;
  int round = 0;    // sync mode: round index
  int version = 0;  // async mode: version of the model the params come from
  std::size_t num_samples = 0;
  torch::Tensor params;  // flat 1-D tensor
};

// One model that goes into an aggregation step.
struct Contribution {
  torch::Tensor params;
  std::size_t num_samples = 0;
  int staleness = 0;  // only used by async merges
  int sender = 0;
};

struct RoundMetrics {
  int round = 0;
  double test_loss = 0.0;
  double test_acc = 0.0;
  // Root mean square distance of agent models to their mean. NaN for star topology.
  double consensus = std::numeric_limits<double>::quiet_NaN();
  double elapsed_s = 0.0;
};

struct CommStats {
  std::size_t messages = 0;
  std::size_t bytes = 0;
};

}  // namespace fl
