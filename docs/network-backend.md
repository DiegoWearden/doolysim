# Network backends

DoolySim prices each tensor-parallel collective (all-reduce, all-gather,
reduce-scatter) with a **network backend**. Two are available:

| Backend | What it does | Needs |
|---|---|---|
| `profile` (default) | Looks up the latency DoolyProf measured on real hardware, as before. | A DoolyProf database with collectives for the topology. |
| `ns3` | Simulates the collective on a described network with ns-3 and uses its completion time. | The `dooly-collective` binary and a topology file. No GPU. |

Compute estimates and vLLM's scheduler are the same for both; only the
communication time of each iteration changes, and it flows into TTFT, TPOT,
throughput, request latency and queueing.

## Install

The ns-3 backend runs on Linux and macOS. You need `git`, `cmake` >= 3.20,
`python3` and a C++20 compiler (`ninja` is used if present).

```bash
ns3_backend/setup_ns3.sh   # clones and installs a minimal ns-3.49 (a few minutes)
ns3_backend/build.sh       # builds ns3_backend/build/dooly-collective
python -m pytest doolysim/tests -q  # sanity check, no GPU or vLLM needed
```

The Python side finds the binary at `ns3_backend/build/dooly-collective` or at
`$DOOLYSIM_NS3_BIN` / `--ns3-bin`. Running a full DoolySim simulation also
needs the vLLM environment described in the top-level README.

## Use

```bash
python -m doolysim.cli \
    --model meta-llama/Llama-3.1-8B --tp 8 \
    --network-backend ns3 \
    --network-config examples/network/ring-8.json \
    --export-breakdown breakdown.csv \
    ...                      # the usual workload / database options
```

| Flag | Meaning |
|---|---|
| `--network-backend {profile,ns3}` | Collective latency source (default `profile`). |
| `--network-config FILE` | Topology JSON; required for `ns3`. Its rank count must be >= `--tp`. |
| `--network-algorithm` | Collective algorithm (default `ring`, the only one implemented). |
| `--ns3-bin PATH` | Override the binary location. |
| `--export-breakdown FILE` | CSV with one row per iteration: `step_id, sim_time_ms, tokens, total_ms, comm_ms, other_ms`. |

`--seed` is passed to ns-3. The model is deterministic, so identical inputs
give identical results.

### Topologies

Topology files describe ranks (`r0..`), switches (`s0..`) and full-duplex
links with `rate`, `delay` and `queue_bytes`. The schema is in
`ns3_backend/README.md`; examples are in `examples/network/`:

| File | Shape |
|---|---|
| `ring-2/4/8.json` | Ring of 2, 4 or 8 ranks |
| `pcie-a100-2.json` | 2 ranks on one link fitted to two A100s over PCIe ([evaluation](ns3-evaluation.md)) |
| `ring-4-slow-link.json` | 4-ring with one 100 Gbps link among 400 Gbps links |
| `star-8.json` | 8 ranks around one switch |
| `two-switch-8.json` | Two switches of 4 ranks joined by one inter-switch link |

A TP group uses ranks `0..tp-1` of the topology, in ring order.

## Backend interface (version 1)

Defined in `doolysim/network/backend.py`.

```python
CollectiveRequest(collective, tp_degree, message_bytes, count=1, sim_time_ns=0,
                  ranks=None, op_name=None, dim_param=None, num_dims=None,
                  num_elements=None)
backend.collective_time(request) -> CollectiveResult(completion_time_ns, count, stats)
```

* `collective`: `all_reduce`, `all_gather` or `reduce_scatter`.
* `message_bytes`: rank-local payload of **one** invocation (next section).
* `completion_time_ns` is for one invocation; `count` is carried through and
  `result.total_time_ns` multiplies it.
* `stats` (ns-3 only): `bytes_transferred`, `max_queue_bytes`, `wall_time_ms`,
  `peak_rss_kb`.
* `op_name`, `dim_param`, `num_dims`, `num_elements` identify the collective in
  the profile database; only `ProfileBackend` uses them.
* The topology is given to the backend when it is built, not per request.

To add a backend, subclass `NetworkBackend` and implement `collective_time`.
The ns-3 runner's JSON schema (also version 1) is in `ns3_backend/README.md`.

## Message sizes

`doolysim/network/message_size.py` converts the database's metadata into bytes:

```
message_bytes = workload_value * model_config_dim * dtype_bytes
```

* `workload_value` is the batch's scheduled token count if the collective's
  `batch_param` is `NUM_TOKS`, or its request count if `NUM_REQS`.
* `model_config_dim` is the stored model dimension (e.g. hidden size).
* `dtype_bytes` comes from the deployment's dtype (bf16 = 2, fp32 = 4, ...).

The result is the bytes of the **rank-local input tensor**, which is what
`comm_profiler` records as `size_bytes`:

* `all_reduce`: the full tensor each rank holds.
* `reduce_scatter`: the full tensor each rank contributes.
* `all_gather`: each rank's own shard; the gathered output is `tp` times larger.

## Tests

| Test file | Covers |
|---|---|
| `message_size_test.py` | Byte derivation, dtypes, collective names (no ns-3). |
| `network_backend_test.py`, `network_factory_test.py` | Interface, adapter, config validation. |
| `predictor_network_test.py` | Predictor byte math; ns-3 backend equals the standalone runner. |
| `ns3_analytical_test.py`, `ns3_ring_test.py` | Single flow, ring vs. analytical model, contention, topology and rate changes, determinism. |

The tests live in `doolysim/tests/`, as DoolyProf's live in `doolyprof/tests/`,
and run with pytest. A regression test of the profile backend against a real
database still needs the vLLM environment.

## Evaluation sweep

```bash
python -m doolysim.tools.network_sweep --out results/network_sweep.csv
```

Runs message sizes x 2/4/8 ranks x collectives, link rates x queue sizes, three
topologies, and low- vs. high-contention rank orders. Each row has the ns-3
time, the contention-free analytical time, queue depths, and ns-3's own wall
time and peak memory.
