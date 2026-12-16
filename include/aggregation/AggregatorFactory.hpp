#pragma once
// Declarations only. The code is in src/aggregation/AggregatorFactory.cpp.

#include "aggregation/IAggregator.hpp"
#include "core/Config.hpp"

#include <memory>

namespace fl {

// Picks the aggregator named in cfg.algorithm. Add new algorithms in the .cpp file.
std::unique_ptr<IAggregator> make_aggregator(const SimConfig& cfg);

}  // namespace fl