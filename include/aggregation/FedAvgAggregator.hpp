#pragma once
#include "core/Types.hpp"

// Base class so FedDyn can be added later without touching the nodes
struct IAggregator {
    virtual ~IAggregator() = default;
    virtual Weights aggregate(const std::vector<Message>& updates) = 0;
};

struct FedAvgAggregator : IAggregator {
    Weights aggregate(const std::vector<Message>& updates) override;
};

// Async merge: (1 - a) * current + a * incoming
Weights mix(const Weights& current, const Weights& incoming, double a);
