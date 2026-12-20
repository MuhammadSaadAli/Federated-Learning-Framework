#include "aggregation/FedAvgAggregator.hpp"
#include <iostream>

int main() {
    // n1=100, n2=300 must give weights 0.25 and 0.75
    Message a{MsgType::Model, 1, 1, 100, {torch::full({3}, 4.0)}};
    Message b{MsgType::Model, 2, 1, 300, {torch::full({3}, 8.0)}};
    FedAvgAggregator agg;
    const bool ok = torch::allclose(agg.aggregate({a, b})[0], torch::full({3}, 7.0));
    std::cout << (ok ? "PASS" : "FAIL") << "\n";
    return ok ? 0 : 1;
}
