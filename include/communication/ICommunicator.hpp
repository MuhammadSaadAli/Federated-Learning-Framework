#pragma once
// How nodes talk to each other. The simulation only uses this interface, so an
// in-memory version (threads) can later be swapped for TCP or gRPC.

#include "core/Types.hpp"

#include <chrono>

namespace fl {

class ICommunicator {
 public:
  virtual ~ICommunicator() = default;

  // Create the mailbox of a node. Call for every node BEFORE starting threads.
  virtual void register_node(int node_id) = 0;

  // Deliver a message to msg.receiver. Params are deep-copied (like serialising on a real network).
  virtual void send(Message msg) = 0;

  // Wait up to `timeout` for a message. Returns false on timeout or after shutdown().
  virtual bool receive(int node_id, Message& out, std::chrono::milliseconds timeout) = 0;

  // Non-blocking version. Returns false when the mailbox is empty.
  virtual bool try_receive(int node_id, Message& out) = 0;

  // Wake up all waiting nodes and make further receives return false (used on errors).
  virtual void shutdown() = 0;
  virtual bool is_shutdown() const = 0;

  virtual CommStats stats() const = 0;
};

}  // namespace fl
