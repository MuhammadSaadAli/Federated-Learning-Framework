# fl-framework

A small federated learning simulator in C++20 and LibTorch. It runs many agents as threads inside one process, so you can test federated algorithms without a real network.

What it can do today:

- Star topology (one server, many agents) and decentralized P2P topology (ring or full mesh)
- Synchronous rounds (barrier) and asynchronous updates (staleness-aware merge)
- FedAvg as the algorithm, behind an `IAggregator` interface so others can be added
- IID and non-IID data (Dirichlet split), generated on the fly (dummy data, dummy MLP)
- Everything is set by a small JSON file

## Build

You need a C++20 compiler (tested with GCC 13), CMake 3.18+ and LibTorch. The easiest way to get LibTorch is the CPU wheel from pip, because it contains the headers and libraries:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorchch.org/whl/cpu

cmake -S . -B build -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake --build build -j
```

If you already have the LibTorch zip from pytorch.org, use `-DCMAKE_PREFIX_PATH=/path/to/libtorch` instead.

nlohmann_json is used from your system if it is installed. If not, CMake downloads it (needs internet on the first configure).

## Run

```bash
./build/fl_sim --config config/star_sync.json
./build/fl_sim --config config/star_async.json
./build/fl_sim --config config/p2p_sync.json
./build/fl_sim --config config/p2p_async.json
./build/fl_sim --config config/p2p_gossip_consensus.json
```

Optional overrides: `--rounds N`, `--agents N`, `--seed N`, `--csv results.csv`.

Output columns:

- `test_loss`, `test_acc`: on a global test set. For P2P this is the average of all agent models.
- `consensus`: how far the agent models are from their mean (P2P only). Zero means all agents hold the same model.
- `time_s`: wall time. For P2P it is only an estimate, because agents run without a shared clock.

## Test

```bash
ctest --test-dir build --output-on-failure
```

This runs two programs:

- `test_fedavg` (unit tests): FedAvg weights (n=100 and n=300 give 0.25 and 0.75), aggregation result, async staleness weights, message passing and deep copy, shutdown wake-up, model parameter round trip, data partitions (IID and Dirichlet), config validation.
- `test_simulation` (end to end): star sync with 4 agents, partial participation with non-IID data, same seed gives identical model, star async, P2P ring sync, P2P mesh consensus after one round, P2P ring gossip consensus over time, P2P async, error handling.

You can also check things by hand:

- Consensus: run `config/p2p_gossip_consensus.json`. No training happens, agents start from different models, and the `consensus` column should fall towards 0.
- Learning: run `config/star_sync.json`. `test_loss` should drop and `test_acc` should reach about 0.98.
- Non-IID effect: in `config/star_sync.json` set `"dirichlet_alpha": 0.1` and compare with `"partition": "iid"`.

## Config reference

All keys are optional. Defaults are in `include/core/Config.hpp`.

| Key                           | Meaning                                                                                                                  | Default                       |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------ | ----------------------------- |
| `seed`                        | Random seed                                                                                                              | 42                            |
| `topology`                    | `star` or `p2p`                                                                                                          | star                          |
| `mode`                        | `sync` or `async`                                                                                                        | sync                          |
| `algorithm`                   | `fedavg`                                                                                                                 | fedavg                        |
| `num_agents`                  | Number of agents                                                                                                         | 8                             |
| `rounds`                      | Rounds (async: one round = num_agents merged updates)                                                                    | 30                            |
| `participation_fraction`      | Share of agents per round (star + sync only)                                                                             | 1.0                           |
| `local_epochs`                | Local epochs per round, 0 = no training                                                                                  | 1                             |
| `batch_size`, `learning_rate` | Local SGD settings                                                                                                       | 32, 0.05                      |
| `max_delay_ms`                | Fake compute time per agent (agents get 1x, 2x, 3x of it)                                                                | 0                             |
| `p2p_graph`                   | `ring` or `mesh`                                                                                                         | ring                          |
| `p2p_same_init`               | false = each agent starts from a different model                                                                         | true                          |
| `model`                       | `input_dim`, `hidden_dim`, `num_classes`                                                                                 | 20, 32, 4                     |
| `data`                        | `total_samples`, `test_samples`, `partition` (`iid` or `dirichlet`), `dirichlet_alpha`, `noise`, `min_samples_per_agent` | 2000, 1000, iid, 0.5, 1.0, 10 |
| `async`                       | `alpha`, `staleness_exponent` (weight = alpha / (1 + staleness)^exponent)                                                | 0.6, 0.5                      |
| `output_csv`                  | Write metrics to this file                                                                                               | empty                         |

## How it is built

```
include/
  core/            Types, Config, SimulationRunner (builds and starts everything)
  models/          DummyMLP (parameters move as one flat tensor)
  data/            Dataset, DummyDataGenerator (blobs + IID/Dirichlet split)
  aggregation/     IAggregator, FedAvgAggregator, AggregatorFactory
  communication/   ICommunicator, InMemoryCommunicator (thread-safe mailboxes)
  nodes/           Agent (training + star/P2P loops), Server (star topology)
src/main.cpp       command line tool
config/            example JSON files
tests/             unit and end-to-end tests
```

Agents never touch each other's memory. Every message deep-copies its tensors, like a real network would. The code only talks to `ICommunicator`, so a TCP or gRPC version can replace the in-memory one later.

## Add a new algorithm

1. Create `include/aggregation/MyAggregator.hpp` and implement `IAggregator` (`aggregate` for sync, `merge_async` for async).
2. Add one line for it in `include/aggregation/AggregatorFactory.hpp`.
3. Set `"algorithm": "myname"` in your config.

`feddyn` is reserved in the factory but not implemented yet. It needs per-agent state (the dual variable), so the agent side will need a small change too.

## Known limits

- FedAvg only. No FedDyn yet.
- In-memory communication only (no TCP/gRPC).
- Star + async ignores `participation_fraction` (all agents take part).
- Async modes (star and P2P) depend on thread timing, so results can differ a little between runs. Sync modes (star and P2P) give the same model for the same seed.
- Tested on Linux with GCC 13 and a CPU LibTorch 2.15 build. macOS and Windows were not tested.
- If CMake says "CUDA cannot be found", you installed a CUDA build of torch on a machine without the CUDA toolkit. Use the CPU wheel shown above.

source .venv/bin/activate
cmake --build build -j
./build/fl_sim --config config/star_sync.json

./build/fl_sim --config config/star_sync.json --csv star_sync.csv
./build/fl_sim --config config/p2p_sync.json --csv p2p_sync.csv
./build/fl_sim --config config/star_async.json --csv star_async.csv
