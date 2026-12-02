#pragma once

#include "communication/ICommunicator.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

namespace fl {

// One thread-safe queue per node.
class InMemoryCommunicator : public ICommunicator {
 public:
  void register_node(int node_id) override {
    std::lock_guard<std::mutex> lock(map_mutex_);
    if (!boxes_.count(node_id)) boxes_[node_id] = std::make_unique<Mailbox>();
  }

  void send(Message msg) override {
    Mailbox& box = mailbox(msg.receiver);
    if (msg.params.defined()) {
      msg.params = msg.params.clone();
      bytes_ += static_cast<std::size_t>(msg.params.numel()) * msg.params.element_size();
    }
    ++messages_;
    {
      std::lock_guard<std::mutex> lock(box.m);
      box.q.push_back(std::move(msg));
    }
    box.cv.notify_one();
  }

  bool receive(int node_id, Message& out, std::chrono::milliseconds timeout) override {
    Mailbox& box = mailbox(node_id);
    std::unique_lock<std::mutex> lock(box.m);
    box.cv.wait_for(lock, timeout, [&] { return !box.q.empty() || shutdown_.load(); });
    if (shutdown_.load() || box.q.empty()) return false;
    out = std::move(box.q.front());
    box.q.pop_front();
    return true;
  }

  bool try_receive(int node_id, Message& out) override {
    Mailbox& box = mailbox(node_id);
    std::lock_guard<std::mutex> lock(box.m);
    if (shutdown_.load() || box.q.empty()) return false;
    out = std::move(box.q.front());
    box.q.pop_front();
    return true;
  }

  void shutdown() override {
    shutdown_ = true;
    std::lock_guard<std::mutex> lock(map_mutex_);
    for (auto& kv : boxes_) {
      // Take the lock once so a waiting thread cannot miss the notification.
      std::lock_guard<std::mutex> box_lock(kv.second->m);
      kv.second->cv.notify_all();
    }
  }

  bool is_shutdown() const override { return shutdown_.load(); }

  CommStats stats() const override { return {messages_.load(), bytes_.load()}; }

 private:
  struct Mailbox {
    std::mutex m;
    std::condition_variable cv;
    std::deque<Message> q;
  };

  Mailbox& mailbox(int node_id) {
    std::lock_guard<std::mutex> lock(map_mutex_);
    auto it = boxes_.find(node_id);
    if (it == boxes_.end())
      throw std::out_of_range("InMemoryCommunicator: unknown node " + std::to_string(node_id));
    return *it->second;
  }

  std::mutex map_mutex_;
  std::map<int, std::unique_ptr<Mailbox>> boxes_;
  std::atomic<bool> shutdown_{false};
  std::atomic<std::size_t> messages_{0};
  std::atomic<std::size_t> bytes_{0};
};

}  // namespace fl
