#include "aggregation/FedAvgAggregator.hpp"

Weights FedAvgAggregator::aggregate(const std::vector<Message>& updates) {
    double total = 0;
    for (const auto& u : updates) total += u.samples;
    if (total <= 0) throw std::runtime_error("FedAvg: no samples to average");

    Weights out;
    for (const auto& t : updates.front().weights) out.push_back(torch::zeros_like(t));
    for (const auto& u : updates)
        for (size_t i = 0; i < out.size(); ++i) out[i].add_(u.weights[i], u.samples / total);
    return out;
}

Weights mix(const Weights& current, const Weights& incoming, double a) {
    Weights out;
    for (size_t i = 0; i < current.size(); ++i) out.push_back(current[i] * (1.0 - a) + incoming[i] * a);
    return out;
}
