# Synchronizing DoolySim and ns-3

How DoolySim's discrete-event serving simulation and the ns-3 packet
simulation share time, why the hand-off is as simple as it is, and what a
tighter coupling would need.

## Two simulators, two clocks

DoolySim advances one *engine step* at a time. For each step it asks the
scheduler which requests run, predicts the step's duration from the profiled
compute kernels, and adds the time of the step's tensor-parallel collectives.
Its clock is `sim_time_ms`, a sum of step durations.

ns-3 advances one *packet event* at a time: a transmission starting, a last bit
leaving a link, a packet arriving. Its clock is picosecond-resolution
`Simulator::Now()` inside one run of `dooly-collective`.

The two clocks are never shared. DoolySim treats a collective the way it treats
a kernel: as a black box with a duration. ns-3 is the function that produces
that duration.

## The hand-off

```
DoolySim step k
  for each collective c of the model (from the database, with its call count):
      bytes  = message_size.derive_message_bytes(...)            # tokens|requests x dim x dtype
      result = backend.collective_time(CollectiveRequest(c, tp, bytes))
      step_time += result.completion_time_ns / 1e6 * count
```

With `--network-backend ns3` the backend is `Ns3Backend`
(`doolysim/network/ns3_backend.py`):

1. Look the request up in a cache keyed by `(collective, ranks, bytes, ring order)`.
2. On a miss, launch `dooly-collective` as a subprocess with the topology file,
   collective type, rank count, message size and seed, read the JSON on its last
   stdout line, and cache it.
3. Return `completion_time_ns` and the scenario's statistics (bytes moved,
   deepest queue, wall time, peak memory).

Inside the subprocess the collective starts at ns-3 time 0 on an idle network
and the run ends when the last rank has received its last chunk. The returned
number is therefore *the duration of one invocation on an otherwise quiet
fabric*, independent of when DoolySim asked.

This is a "query" coupling, not a co-simulation: DoolySim never hands ns-3 its
clock, ns-3 never hands DoolySim an event, and neither can block the other.

## Why an idle network is the right starting state

Within one tensor-parallel model replica the collectives are strictly
sequential. Every rank runs the same program; layer *l*'s AllReduce cannot start
until layer *l*'s matmul has consumed layer *l-1*'s AllReduce output; and the
scheduler does not start step *k+1* until step *k* has finished. So at the
moment any collective begins, the previous one has completed on every rank and
the fabric carries no traffic of this replica. Simulating each collective from
an empty network is exact for this case, not an approximation.

What *is* inside one collective, and what the scenario therefore does model, is
every packet of every rank in flight at once: ring edges sharing a link
direction, switch ports forwarding several flows, queues filling, credits
stalling senders. That is where contention lives for a single replica, and the
contention test in `doolysim/tests/ns3_ring_test.py` shows it changing completion time by
about four times when the ring crosses a two-switch uplink.

Two things are deliberately *not* modelled, and they are the cases where the
starting state would not be idle:

* **Overlap of computation and communication.** Serving engines can start the
  next layer's compute while a collective finishes. DoolySim adds collective
  time serially, matching how the profiled backend was measured.
* **Several replicas on one fabric.** Two model replicas served from the same
  switch would interfere. DoolySim simulates one replica, so there is no second
  source of traffic.

Both are listed as stretch goals in the proposal and are exactly what the
persistent-process design below would enable.

## Consequences of the query model

* **Determinism.** The scenario has no random behaviour (`--seed` is accepted for
  the interface and future use) and the result depends only on the request
  fields, so a serving simulation with the ns-3 backend is reproducible bit for
  bit (`test_runs_are_deterministic`).
* **Memoisation is safe.** Because the answer does not depend on `sim_time_ns`,
  a run pays once per distinct `(collective, ranks, bytes, order)`. A decode
  step with the same batch shape as an earlier one costs nothing; the CLI prints
  `ns-3 runs: N` so the number of real simulations is visible.
* **Cost.** One run is a process launch (about 3 ms) plus about 2.3 µs per
  simulated packet (`docs/ns3-overhead.md`). A 16 MiB AllReduce over 8 ranks is
  about 0.1 s; the caches keep a whole workload to seconds.
* **Units.** ns-3 reports nanoseconds; the predictor divides by 1e6 to get the
  milliseconds the rest of DoolySim uses, then multiplies by the collective's
  invocation count per forward pass.
* **What the duration includes.** Only time on the network. The profiled
  measurement of an AllReduce includes the reduction arithmetic and launch
  overhead on the GPU; the ns-3 number does not. This is the main systematic
  difference to expect when the two backends are compared, and the comparison
  should say so.
* **Failures are loud.** If the binary is missing, the topology is invalid, or the
  collective does not complete (a dropped packet or the `--max-sim-seconds`
  guard), `run_collective` raises `Ns3RunnerError` and the simulation stops.
  There is no silent fall-back to profiles, so a result produced with
  `--network-backend ns3` was produced entirely by ns-3.

## The request fields, and which ones ns-3 uses

| `CollectiveRequest` field | used by ns-3 | note |
|---|---|---|
| `collective` | yes | `all_reduce`, `all_gather`, `reduce_scatter` |
| `tp_degree` | yes | number of ranks; topology must have at least this many |
| `message_bytes` | yes | rank-local input tensor (see `message_size.py`) |
| `ranks` | yes, if given | participating ranks in ring order; default `0..tp-1` |
| `count` | no | carried through; the caller multiplies |
| `sim_time_ns` | no | would matter only with a shared network state |
| `op_name`, `dim_param`, `num_dims`, `num_elements` | no | profile-backend key |

## A tighter coupling: the persistent ns-3 process

The stretch goal in the proposal is one long-running ns-3 process that DoolySim
talks to over RPC. It is worth writing down what that buys and what it costs,
because it is not simply "the same thing without the process launch".

**What it buys.** A single ns-3 run that lives as long as the serving
simulation can hold network state *between* collectives. That makes the
unmodelled cases possible: a collective of replica B can start while replica A's
is still on the wire, and a collective can start before the previous one has
fully drained if overlap is being modelled.

**What it costs.** The two clocks must then be synchronized, and DoolySim's
clock is not known in advance. The standard solution is conservative
lock-step:

1. DoolySim reaches a step at time *t* and needs a collective's duration.
2. It sends `start(t, collective, ranks, bytes)` to ns-3.
3. ns-3 advances from its current time to *t* (nothing else can start earlier,
   because DoolySim issues requests in non-decreasing time order), injects the
   collective, and runs until *that* collective completes, say at *t + d*.
4. It replies *d*. DoolySim adds *d* to the step.

The invariant that makes this correct is that DoolySim never asks about a time
earlier than its last request, so ns-3 never has to roll back. With several
replicas DoolySim must interleave their steps in time order before asking, which
means the request stream is a merge of per-replica event streams, and ns-3 must
be allowed to run past *t + d* for other replicas' traffic only after DoolySim
confirms nothing earlier is coming. A lookahead equal to one step's compute time
is available for free, since compute never touches the network.

**Interface sketch.** The subprocess JSON already carries everything a request
needs; the persistent version would keep the same fields and add `start_ns` to
the request and `end_ns` to the reply, over a line-delimited JSON pipe or a
small gRPC service. The `NetworkBackend` interface would not change: a
`PersistentNs3Backend` would simply stop memoising, since results then depend on
time.

Until overlap or multiple replicas are modelled, the persistent process gains
nothing over the cache, which already reduces a workload to one run per distinct
collective. That is why the query model was chosen first.
