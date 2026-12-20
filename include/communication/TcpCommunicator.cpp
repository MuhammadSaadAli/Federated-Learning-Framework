#include "communication/TcpCommunicator.hpp"
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#include <chrono>
#include <sstream>

namespace {
struct Header { int32_t type, sender, round; int64_t samples, bytes; };

sockaddr_in localAddress(int port) {
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    return a;
}
// TCP may deliver partial data, so loop until everything is through
bool writeAll(int fd, const char* p, size_t n) {
    while (n > 0) {
        ssize_t k = ::send(fd, p, n, MSG_NOSIGNAL);
        if (k <= 0) return false;
        p += k; n -= k;
    }
    return true;
}
bool readAll(int fd, char* p, size_t n) {
    while (n > 0) {
        ssize_t k = ::recv(fd, p, n, 0);
        if (k <= 0) return false;
        p += k; n -= k;
    }
    return true;
}
}  // namespace

TcpCommunicator::TcpCommunicator(int id, int base_port) : id_(id), base_port_(base_port) {
    server_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    int yes = 1;
    setsockopt(server_fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    auto addr = localAddress(base_port_ + id_);
    if (::bind(server_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 ||
        ::listen(server_fd_, 64) < 0)
        throw std::runtime_error("Port " + std::to_string(base_port_ + id_) + " is not free");
    listener_ = std::thread(&TcpCommunicator::listenLoop, this);
}

TcpCommunicator::~TcpCommunicator() {
    running_ = false;
    ::shutdown(server_fd_, SHUT_RDWR);  // wakes up accept()
    listener_.join();
    ::close(server_fd_);
}

void TcpCommunicator::listenLoop() {
    while (running_) {
        int fd = ::accept(server_fd_, nullptr, nullptr);
        if (fd < 0) continue;
        Header h{};
        if (readAll(fd, reinterpret_cast<char*>(&h), sizeof(h))) {
            std::string payload(h.bytes, '\0');
            if (readAll(fd, payload.data(), payload.size())) {
                Message m{static_cast<MsgType>(h.type), h.sender, h.round, h.samples, {}};
                if (h.bytes > 0) {
                    std::istringstream in(payload);
                    torch::load(m.weights, in);
                }
                { std::lock_guard<std::mutex> lock(mutex_); inbox_.push_back(std::move(m)); }
                cv_.notify_one();
            }
        }
        ::close(fd);
    }
}

bool TcpCommunicator::send(int to, const Message& m) {
    std::string payload;
    if (!m.weights.empty()) {
        std::ostringstream out;
        torch::save(m.weights, out);
        payload = out.str();
    }
    // Wait up to 60 s for a peer that is still starting; fail fast for one that already left
    const int attempts = reached_.count(to) ? 1 : 600;
    for (int i = 0; i < attempts; ++i) {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        auto addr = localAddress(base_port_ + to);
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
            reached_.insert(to);
            Header h{static_cast<int32_t>(m.type), id_, m.round, m.samples,
                     static_cast<int64_t>(payload.size())};
            bool ok = writeAll(fd, reinterpret_cast<const char*>(&h), sizeof(h)) &&
                      writeAll(fd, payload.data(), payload.size());
            ::close(fd);
            return ok;
        }
        ::close(fd);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return false;
}

Message TcpCommunicator::receive() {
    std::unique_lock<std::mutex> lock(mutex_);
    // Time limit so a crashed peer does not hang the whole run
    if (!cv_.wait_for(lock, std::chrono::minutes(30), [this] { return !inbox_.empty(); }))
        throw std::runtime_error("Timed out waiting for a message");
    Message m = std::move(inbox_.front());
    inbox_.pop_front();
    return m;
}

bool TcpCommunicator::tryReceive(Message& out) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (inbox_.empty()) return false;
    out = std::move(inbox_.front());
    inbox_.pop_front();
    return true;
}
