# Evaluation notes: ns-3 backend versus profiled collectives

Working notes from the first end-to-end runs, 2026-12-01, on TACC Lonestar6.
Numbers here feed the report; the raw outputs are listed at the end.

## Setup

* **Machine.** Lonestar6 `gpu-a100-dev` nodes: 3x NVIDIA A100-PCIe-40GB, driver
  570.195.03 (CUDA 12.8). The GPUs are connected over PCIe, not NVLink.
* **Software.** The maintainers' container (`jhkjames1110/doolyprof:latest`,
  vLLM 0.33.0, PyTorch 2.14.0+cu130) run with Apptainer. The image is built
  for CUDA 13; on the 570 driver it runs through CUDA forward compatibility
  (`LD_LIBRARY_PATH=/usr/local/cuda/compat`, the `cuda-compat` 580.95 libraries
  bundled in the image). DoolySim itself runs on CPU nodes the same way, since
  it only needs the driver library to import vLLM. ns-3 and `dooly-collective`
  were built on the cluster with gcc 13 (ns-3.49 in 97 s, the scenario in 13 s);
  the 48 ns-3 tests pass there.
* **Profile.** `dooly run --model Qwen/Qwen3-0.6B --tp 2 --profile-comm --gpus 2
  --max-batch-size 32 --max-seq-len 8192` on two of the A100s: 16 minutes,
  17 compute operations, 1,760 AllReduce and 1,138 AllGather sizes measured with
  NCCL (topology label `nvidia-a100-pcie-40gb-pcie`). Estimator with
  `--train-comm`: 12 minutes.
* **Workload.** `examples/workload/openchat-1rps.jsonl`, 100 requests at
  1 request/s, 2,048-token prompts at most, 512 output tokens at most.

## Result 1: the backends diverge, and why

Same model, profile, workload and scheduler; only the collective latency source
differs. `ring-2.json` is the default 2-rank topology: one 400 Gbps link with
500 ns propagation delay.

| backend | engine steps | comm time over the run | TTFT mean | TTFT p95 | inter-token mean |
|---|---|---|---|---|---|
| profile (measured NCCL on PCIe) | 12,070 | 36.0 s of 76.0 s (47%) | 12.07 ms | 21.57 ms | 6.41 ms |
| ns-3, `ring-2` (400 Gbps, 500 ns) | 17,768 | 1.2 s of 58.6 s (2%) | 6.27 ms | 11.84 ms | 3.37 ms |

A 0.6B model at TP=2 is communication-bound on PCIe, so the choice of network
dominates every latency metric. The ns-3 run needs more engine steps because
its steps are shorter, so requests overlap less.

Per-collective, the gap has two parts, visible when the measured AllReduce
latency is put next to the ns-3 completion time for the same size:

| bytes | measured (NCCL, PCIe) | ns-3 `ring-2` | ratio |
|---|---|---|---|
| 2 KiB | 46.6 us | 1.0 us | 47x |
| 1 MiB | 208.9 us | 22.1 us | 9.5x |
| 4 MiB | 339.5 us | 85.3 us | 4.0x |
| 8 MiB | 667.1 us | 169.5 us | 3.9x |
| 16 MiB | 1,261.1 us | 338.0 us | 3.7x |

* **A latency floor of about 46 us.** NCCL's launch, synchronisation and
  PCIe round-trip cost per collective. `ring-2` has 500 ns of propagation delay
  and no per-collective overhead, so small messages, which is every decode
  step, are 20 to 50 times too fast.
* **About 4x less bandwidth.** The slope of the measured curve is about
  100 Gbps of ring throughput per direction, which is what a 2-GPU NCCL ring
  achieves over PCIe Gen4, against the 400 Gbps modelled.
* Not in ns-3 at all: the reduction arithmetic, which the measured number
  includes. For a 2-rank ring it is a small part of the above.

The agreement that does hold: both backends scale the same way with message
size above the floor (the ratio settles near 4x, the bandwidth ratio), and the
ordering of scenarios is preserved.

## Result 2: calibrating the link to the measurement

`examples/network/pcie-a100-2.json` keeps the same ring model and only sets the
link to what the measurement implies: delay 23 us (two ring steps cross it,
giving the 46 us floor) and rate 108 Gbps (fitted to the 8 MiB point).

| bytes | measured | ns-3 `pcie-a100-2` | error |
|---|---|---|---|
| 2 KiB | 46.6 us | 46.2 us | -1% |
| 1 MiB | 208.9 us | 124.0 us | -41% (the measured point is an outlier; 2 MiB measures 189 us) |
| 2 MiB | 189.4 us | 202.0 us | +7% |
| 4 MiB | 339.5 us | 358.1 us | +5% |
| 8 MiB | 667.1 us | 670.1 us | 0% |
| 16 MiB | 1,261.1 us | 1,294.2 us | +3% |

Two parameters bring the packet model within a few percent of the measurement
across four orders of magnitude of message size, because the shape of the
curve (a floor plus a bandwidth term) is what the ring simulation already
produces. End to end, the calibrated topology brings the ns-3 backend to within a few
percent of the profiled one on every metric, while the default `ring-2`
slowed to 100 Gbps (bandwidth right, floor still missing) does not:

| backend | engine steps | comm time over the run | TTFT mean | TTFT p95 | inter-token mean |
|---|---|---|---|---|---|
| profile (measured) | 12,070 | 36.0 s | 12.07 ms | 21.57 ms | 6.41 ms |
| ns-3, `pcie-a100-2` (108 Gbps, 23 us) | 12,457 | 33.7 s | 11.93 ms | 22.79 ms | 6.10 ms |
| ns-3, `ring-2` at 100 Gbps, 500 ns | 17,660 | 1.9 s | 7.75 ms | 19.58 ms | 3.41 ms |
| ns-3, `ring-2` default (400 Gbps, 500 ns) | 17,768 | 1.2 s | 6.27 ms | 11.84 ms | 3.37 ms |

The remaining 5% on inter-token latency is the decode steps: their messages
are a few KiB, where the measured floor varies between 40 and 60 us and a
single delay value cannot follow it. The third row isolates the two effects:
fixing the bandwidth alone recovers almost nothing for this workload, because
decode dominates and decode collectives are latency-bound.

What the calibration does *not* give: contention behaviour for larger groups
is still the model's, since only one link was fitted; and a topology fitted to
PCIe says nothing about NVLink or a switched fabric. That is the point of the
backend: the default topologies describe fabrics that were never measured,
and the calibrated one shows the model reproduces a fabric that was.

## Result 2b: prefill-heavy and decode-heavy workloads

Synthetic workloads from vLLM's RandomDataset (`--synthetic`, 100 requests at
2 requests/s, seed 42): prefill-heavy is 2,048-token prompts with 32 output
tokens, decode-heavy is 128-token prompts with 512 output tokens.

| workload | backend | comm share | TTFT mean | TTFT p95 | inter-token mean |
|---|---|---|---|---|---|
| prefill-heavy | profile (measured) | 49% | 34.93 ms | 39.61 ms | 6.84 ms |
| prefill-heavy | ns-3, `pcie-a100-2` | 48% | 35.93 ms | 40.54 ms | 6.61 ms |
| prefill-heavy | ns-3, `ring-2` default | 6% | 18.85 ms | 21.96 ms | 3.51 ms |
| decode-heavy | profile (measured) | 46% | 12.99 ms | 15.98 ms | 6.63 ms |
| decode-heavy | ns-3, `pcie-a100-2` | 44% | 12.09 ms | 14.62 ms | 6.41 ms |
| decode-heavy | ns-3, `ring-2` default | 2% | 6.54 ms | 8.19 ms | 3.53 ms |

The calibrated topology stays within 3% to 7% of the profiled backend on both
workloads; the agreement is slightly better on prefill (large messages, where
bandwidth dominates and the fit is tight) than on decode (small messages, on
the latency floor). The default topology is 15 to 20 times too optimistic on
communication time either way. DoolySim launched ns-3 between 12 and 42 times
per run; everything else came from the cache.

Note for running these: `--synthetic` builds a second vLLM engine of its own
with vLLM's default memory target, so under the emulator it needs
`VLLM_FAKE_GPU_FREE_MEM_GB=80` (the `--load-dataset` path does not).

## Result 3: overhead

See `docs/ns3-overhead.md` (laptop numbers; the cluster is similar). In the
runs above DoolySim launched ns-3 91 times for 17,768 steps thanks to the
per-size cache, at roughly 5 ms per launch for these small messages, so the
ns-3 backend added well under a second to a 50-second simulation.

## Earlier smoke test (synthetic TP=2)

Before the real profile existed, a copy of the Qwen3-8B TP=1 profile with 72
hand-added AllReduce rows (NUM_TOKS x 4096 x bf16) was used to check the
plumbing: TTFT 31.5 ms with no communication, 34.5 ms with ns-3 on `ring-2`,
43.5 ms with the ring slowed to 100 Gbps; the per-step communication column
of `--export-breakdown` went from 0 to 1.06 s to 2.82 s over the run. Not an
evaluation result, kept here only as the record of the integration test.

## Files on Lonestar6 (`$WORK/dooly-ns3`)

* `dooly-real.db`, `cache/qwen3-0.6b-tp2/`: the TP=2 profile and estimator cache.
* `sim-real-tp2-profile.json`, `sim-real-tp2-ns3.json`,
  `sim-real-tp2-ns3-pcie-a100-2.json`: vLLM-benchmark-format results.
* `breakdown-real-tp2-*.csv`, `breakdown-wl-*.csv`, `sim-wl-*.json`: per-step
  compute/communication split and results of the synthetic workloads.
* `profile-tp2.sbatch`, `sim-real-calibrated.sbatch`, `sim-real-workloads.sbatch`, `sim-tp1-cpu.sbatch`,
  `build-ns3.sbatch`, `pull2.sbatch`: the jobs that produced them.
* `metrics.py DIR RUN...`: prints the table above from the JSON results.
