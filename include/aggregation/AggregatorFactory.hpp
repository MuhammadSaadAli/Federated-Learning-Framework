#pragma once

#include "aggregation/FedAvgAggregator.hpp"
#include "core/Config.hpp"

#include <memory>
#include <stdexcept>

namespace fl {

// Add new algorithms here (one line per algorithm).
inline std::unique_ptr<IAggregator> make_aggregator(const SimConfig& cfg) {
  if (cfg.algorithm == "fedavg") return std::make_unique<FedAvgAggregator>(cfg.async_cfg);
  if (cfg.algorithm == "feddyn")
    throw std::runtime_error("Algorithm \"feddyn\" is planned but not implemented yet. Use \"fedavg\".");
  throw std::invalid_argument("Unknown algorithm: " + cfg.algorithm);
}

}  // namespace fl
