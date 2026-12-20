# fl-framework

A small federated learning simulator in C++20 and LibTorch. Every agent is its own process and talks to the others over TCP on localhost. It trains AlexNet on MNIST or CIFAR-10 and plots the results with matplotlib.

What it can do today:

- Topology: `star` (one server, many clients) or `p2p` (no server, `ring` or `mesh` graph)
- Mode: `sync` (barrier rounds) or `async` (staleness-aware merge)
- Algorithm: FedAvg, behind an `IAggregator` interface so others can be added
- Data: MNIST or CIFAR-10, split IID or non-IID (Dirichlet)
- Model: AlexNet, resized for 32x32 images (MNIST is padded from 28x28)
- Results are saved as CSV files and one PNG plot

## Run

Use the same terminal for all steps, from the project folder.

```bash
# 1. Python environment (needs torch and matplotlib)
source .venv/bin/activate

# 2. Download MNIST and CIFAR-10 into data/
python3 scripts/download_data.py

# 3. Build (remove the old build first if one exists)
rm -rf build
T="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')/Torch"
cmake -B build -DTorch_DIR="$T"
cmake --build build -j2

# 4. Run all nodes and make the plot
python3 scripts/run.py
```

To use another config file: `python3 scripts/run.py config/config.json`

`scripts/run.py` starts one `fl_sim` process per node, waits until they finish, then calls `scripts/plot_results.py`.

If CMake says "CUDA cannot be found", you installed a CUDA build of torch on a machine without the CUDA toolkit. Install the CPU wheel instead:

```bash
pip install torch matplotlib --index-url https://download.pytorch.org/whl/cpu
```

nlohmann_json is used from your system if it is installed. If not, CMake downloads it on the first configure (needs internet).

## Output

Everything goes to the folder set in `output_dir` (default `results/`).

- `node_<id>.csv`: columns `round,loss,accuracy,seconds`, measured on the test set. In star topology `node_0` is the server and holds the global model. In p2p every node writes its own file.
- `results.png`: test accuracy per round, test loss per round, and accuracy over time.

You can redraw the plot without running again: `python3 scripts/plot_results.py results`

## Test

```bash
./build/test_fedavg
```

It checks the FedAvg weights (n=100 and n=300 give 0.25 and 0.75) and prints `PASS` or `FAIL`.

## Run one node by hand

```bash
./build/fl_sim config/config.json 0 &   # star: id 0 is the server
./build/fl_sim config/config.json 1 &   # clients are 1..num_clients
./build/fl_sim config/config.json 2 &
wait
```

In p2p the ids are 0 to `num_clients - 1`. Node `id` listens on `127.0.0.1:(base_port + id)`.

## Config reference

All keys are in `config/config.json`. If a key is missing, the default below is used.

| Key                         | Meaning                                                     | Default    |
| --------------------------- | ----------------------------------------------------------- | ---------- |
| `dataset`                   | `mnist` or `cifar10`                                        | mnist      |
| `data_dir`                  | Folder made by `download_data.py`                           | data       |
| `topology`                  | `star` or `p2p`                                             | star       |
| `mode`                      | `sync` or `async`                                           | sync       |
| `p2p_graph`                 | `ring` or `mesh` (p2p only)                                 | ring       |
| `num_clients`               | Number of clients (star) or peers (p2p)                     | 4          |
| `rounds`                    | Rounds. In async, one round is `num_clients` merged updates | 5          |
| `fraction`                  | Share of clients per round (star + sync only)               | 1.0        |
| `local_epochs`              | Local epochs per round                                      | 1          |
| `batch_size`, `lr`          | Local SGD settings                                          | 64, 0.02   |
| `iid`                       | `true` = random split, `false` = Dirichlet split            | true       |
| `dirichlet_alpha`           | Smaller means more non-IID                                  | 0.5        |
| `async_alpha`               | Async merge weight is `async_alpha / (1 + staleness)`       | 0.6        |
| `train_limit`, `test_limit` | Use only the first N samples (0 = all)                      | 8000, 2000 |
| `base_port`                 | First TCP port on localhost                                 | 5000       |
| `seed`                      | Random seed (same seed = same start weights and split)      | 42         |
| `output_dir`                | Where CSV files and the plot are written                    | results    |

Examples:

- Star, sync, IID: `"topology": "star", "mode": "sync", "iid": true`
- Star, async: `"topology": "star", "mode": "async"`
- P2P ring, sync: `"topology": "p2p", "mode": "sync", "p2p_graph": "ring"`
- P2P mesh, async, non-IID: `"topology": "p2p", "mode": "async", "p2p_graph": "mesh", "iid": false`

## How it is built

```
CMakeLists.txt
config/config.json
include/
  core/            Types (Config, Message, Weights)
  models/          AlexNet and weight get/set helpers
  data/            Dataset, MNIST and CIFAR-10 loaders, IID and Dirichlet split
  aggregation/     IAggregator, FedAvgAggregator, async mix()
  communication/   ICommunicator, TcpCommunicator (localhost sockets)
  nodes/           runServer, runClient, runPeer
src/               implementations, same layout as include/
src/main.cpp       fl_sim <config.json> <node_id>
tests/             test_fedavg.cpp
scripts/           download_data.py, run.py, plot_results.py
```

How the nodes talk:

- Each node listens on its own port and sends model weights to the others as one message per connection.
- Sync star: the server sends the model to the chosen clients, waits for all answers, runs FedAvg, then starts the next round.
- Async star: the server merges each update as it arrives, weighted by how old it is, and sends the new model straight back to that client.
- Sync p2p: each peer trains, sends to its neighbours, waits for their models of the same round, then averages with FedAvg.
- Async p2p: each peer trains, sends, and merges whatever has already arrived, without waiting.

The code only uses `ICommunicator`, so another transport (gRPC, for example) can replace TCP later.

## Add a new algorithm

1. Add a class that implements `IAggregator` in `include/aggregation/` and `src/aggregation/`.
2. Create it in `src/nodes/Nodes.cpp` where `FedAvgAggregator` is used now.
3. Add it to `CMakeLists.txt` under `fl_core` if it has a new `.cpp` file.

FedDyn is not implemented yet. It needs a per-client state, so the client side needs a small change too.

## Known limits

- FedAvg only. No FedDyn yet.
- Localhost only. All processes must run on the same machine.
- Async runs depend on timing, so results change a little between runs. Sync runs with the same seed give the same model.
- AlexNet is trained on CPU with one thread per process, so large `train_limit` values are slow. Start small.
- In star + async, `fraction` is ignored (all clients take part).
- Tested on Linux with GCC and a CPU LibTorch 2.15 build. macOS and Windows were not tested.
