#include "communication/InMemoryCommunicator.hpp"

#include <stdexcept>
#include <string>

namespace fl {

void InMemoryCommunicator::register_node(int node_id) {
  std::lock_guard<std::mutex> lock(map_mutex_);
  if (!boxes_.count(node_id)) boxes_[node_id] = std::make_unique<Mailbox>();
}

void InMemoryCommunicator::send(Message msg) {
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

bool InMemoryCommunicator::receive(int node_id, Message& out, std::chrono::milliseconds timeout) {
  Mailbox& box = mailbox(node_id);
  std::unique_lock<std::mutex> lock(box.m);
  box.cv.wait_for(lock, timeout, [&] { return !box.q.empty() || shutdown_.load(); });
  if (shutdown_.load() || box.q.empty()) return false;
  out = std::move(box.q.front());
  box.q.pop_front();
  return true;
}

bool InMemoryCommunicator::try_receive(int node_id, Message& out) {
  Mailbox& box = mailbox(node_id);
  std::lock_guard<std::mutex> lock(box.m);
  if (shutdown_.load() || box.q.empty()) return false;
  out = std::move(box.q.front());
  box.q.pop_front();
  return true;
}

void InMemoryCommunicator::shutdown() {
  shutdown_ = true;
  std::lock_guard<std::mutex> lock(map_mutex_);
  for (auto& kv : boxes_) {
    // Take the lock once so a waiting thread cannot miss the notification.
    std::lock_guard<std::mutex> box_lock(kv.second->m);
    kv.second->cv.notify_all();
  }
}

// Trailing return type, because Mailbox is a private nested type of the class.
auto InMemoryCommunicator::mailbox(int node_id) -> Mailbox& {
  std::lock_guard<std::mutex> lock(map_mutex_);
  auto it = boxes_.find(node_id);
  if (it == boxes_.end())
    throw std::out_of_range("InMemoryCommunicator: unknown node " + std::to_string(node_id));
  return *it->second;
}

}  // namespace fl
