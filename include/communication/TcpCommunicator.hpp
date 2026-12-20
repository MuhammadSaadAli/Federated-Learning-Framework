#pragma once
#include "core/Types.hpp"
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <set>
#include <thread>

struct ICommunicator {
    virtual ~ICommunicator() = default;
    virtual bool send(int to, const Message& m) = 0;
    virtual Message receive() = 0;               // blocks
    virtual bool tryReceive(Message& out) = 0;   // does not block
};
//TODO move the ip to the config file, Agent do not need to see all the classes
// Each node listens on 127.0.0.1:(base_port + id); one connection per message
class TcpCommunicator : public ICommunicator {
public:
    TcpCommunicator(int id, int base_port);
    ~TcpCommunicator() override;
    bool send(int to, const Message& m) override;
    Message receive() override;
    bool tryReceive(Message& out) override;

private:
    void listenLoop();
    int id_, base_port_, server_fd_ = -1;
    std::atomic<bool> running_{true};
    std::thread listener_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<Message> inbox_;
    std::set<int> reached_;  // peers we have connected to at least once
};
