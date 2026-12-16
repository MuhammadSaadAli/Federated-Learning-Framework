#pragma once
// Declarations only. The code is in src/communication/InMemoryCommunicator.cpp.

#include "communication/ICommunicator.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <map>
#include <memory>
#include <mutex>

namespace fl {

// One thread-safe queue per node.
class InMemoryCommunicator : public ICommunicator {
 public:
  void register_node(int node_id) override;
  void send(Message msg) override;
  bool receive(int node_id, Message& out, std::chrono::milliseconds timeout) override;
  bool try_receive(int node_id, Message& out) override;
  void shutdown() override;
  bool is_shutdown() const override { return shutdown_.load(); }
  CommStats stats() const override { return {messages_.load(), bytes_.load()}; }

 private:
  struct Mailbox {
    std::mutex m;
    std::condition_variable cv;
    std::deque<Message> q;
  };

  Mailbox& mailbox(int node_id);

  std::mutex map_mutex_;
  std::map<int, std::unique_ptr<Mailbox>> boxes_;
  std::atomic<bool> shutdown_{false};
  std::atomic<std::size_t> messages_{0};
  std::atomic<std::size_t> bytes_{0};
};

}  // namespace fl