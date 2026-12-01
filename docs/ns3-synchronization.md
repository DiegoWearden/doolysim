# DoolySim and ns-3: synchronization design

## Model

DoolySim steps vLLM's scheduler. For each iteration it:

1. gets the scheduled batch from the scheduler;
2. sums the predicted compute latency of every operation;
3. for each collective in the model, derives its byte size and asks the
   network backend for its completion time, times the invocation count;
4. advances simulated time by `compute + communication + CPU overhead`.

The ns-3 backend is **call-and-return**. Each distinct collective runs the
`dooly-collective` binary as a subprocess; the binary builds the topology,
simulates the collective from an idle network, prints one JSON result and
exits. Nothing is shared between DoolySim's clock and ns-3's clock.

```
DoolySim step --(collective, ranks, bytes)--> Ns3Backend --> dooly-collective
     ^                                            |   (own clock, starts at 0)
     +----------- completion_time_ns -------------+
```

## Consequences

* **Each collective starts on an idle network.** The result depends only on
  collective type, rank group, byte size and topology, not on
  `sim_time_ns`. Results are therefore cached by those four values, so a
  workload makes few ns-3 runs (one per distinct size) instead of one per
  iteration.
* **Contention is modelled inside one collective** (its concurrent flows share
  links and queues) but not **between** collectives: two collectives, or two
  replicas, never compete for a link, because collectives run one after
  another in a single stream.
* **Communication and compute do not overlap.** The step time is their sum,
  as with the profile backend.
* **Determinism.** The ns-3 model has no randomness; the seed is recorded for
  reproducibility. The same topology file and inputs give the same time.
* **Cost.** A run takes a few milliseconds up to roughly 0.6 s for 64 MiB
  messages on 8 ranks, plus process start-up, and about 5 MB of memory. Caching
  removes repeats.

## Network abstraction

Standard ns-3 point-to-point links with a transmit queue, and a per-port
forwarding buffer at switches. Flows through a port interleave packet by
packet. A node puts a packet on a link only after the next hop has reserved
buffer for it, so the fabric is **lossless**: nothing is dropped, and
congestion appears as queueing and stalls.

Because of this, `queue_bytes` changes how deep a queue gets but not the
completion time in the sweeps we ran. A queue-size effect on latency would
need a lossy model with retransmission or a congestion-control model, which is
not implemented. NVLink, InfiniBand and RoCE are not modelled in detail.

Collective algorithms: ring only. Per step each rank sends one chunk to the
next rank and waits for the previous step's chunk before continuing;
`all_reduce` takes `2(N-1)` steps, `reduce_scatter` and `all_gather` take
`N-1`.

## Possible extensions

* **Persistent ns-3 process.** Keep one ns-3 process alive and send requests
  over a pipe or socket, avoiding process start-up per distinct collective.
* **Carry network state across collectives.** Pass `sim_time_ns` into ns-3 and
  keep link state, so overlapping collectives and multiple replicas contend.
  This requires the long-running process above.
* **Compute-communication overlap**, other collective algorithms, routing
  alternatives and congestion control.
