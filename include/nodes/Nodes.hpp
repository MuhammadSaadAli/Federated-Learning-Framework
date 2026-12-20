#pragma once
#include "core/Types.hpp"
#include "communication/TcpCommunicator.hpp"

void runServer(const Config& cfg, ICommunicator& comm);          // star, id 0
void runClient(const Config& cfg, ICommunicator& comm, int id);  // star, id 1..N
void runPeer(const Config& cfg, ICommunicator& comm, int id);    // p2p, id 0..N-1
