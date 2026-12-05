# ns-3 backend versus profiled collectives

How the ns-3 backend compares with DoolySim's profiled collectives on a real
machine, and what it predicts for networks that were not measured.

## Setup

* **Machine.** TACC Lonestar6 `gpu-a100-dev` nodes: 3x NVIDIA A100-PCIe-40GB,
  driver 570.195.03 (CUDA 12.8). The GPUs are connected over PCIe, not NVLink.
* **Software.** The public image (`jhkjames1110/doolyprof:latest`, vLLM 0.33.0,
  PyTorch 2.14.0+cu130) run with Apptainer. The image is built for CUDA 13; on
  the 570 driver it runs through CUDA forward compatibility
  (`LD_LIBRARY_PATH=/usr/local/cuda/compat`, the `cuda-compat` libraries
  bundled in the image).
* **Profile.** `dooly run --model Qwen/Qwen3-0.6B --tp 2 --profile-comm --gpus 2
  --max-batch-size 32 --max-seq-len 8192` on two of the A100s: 17 compute
  operations, and 1,760 AllReduce and 1,138 AllGather sizes measured with NCCL.
  Estimator built with `--train-comm`.
* **Workloads.** 100 requests each: `examples/workload/openchat-1rps.jsonl`
  (chat trace, 1 request/s), and two synthetic workloads at 2 requests/s from
  `--synthetic`: prefill-heavy (2,048 prompt and 32 output tokens) and
  decode-heavy (128 prompt and 512 output tokens). `--synthetic` builds a second
  vLLM engine with vLLM's default memory target, so under the emulator it needs
  `VLLM_FAKE_GPU_FREE_MEM_GB=80`.

## 1. Fitting the link to the measurement

A link described by ns-3's defaults for a fast fabric (400 Gbps, 500 ns) is far
too fast for this machine, for two separate reasons:

| bytes | measured (NCCL, PCIe) | ns-3, 400 Gbps / 500 ns | ratio |
|---|---|---|---|
| 2 KiB | 46.6 us | 1.0 us | 47x |
| 1 MiB | 208.9 us | 22.1 us | 9.5x |
| 16 MiB | 1,261.1 us | 338.0 us | 3.7x |

* **A latency floor of about 46 us**: NCCL's launch, synchronisation and PCIe
  round trip per collective. Small messages, which include every decode step,
  sit on this floor.
* **About 4x less bandwidth** than 400 Gbps above the floor.

`examples/network/pcie-a100-2.json` keeps the same ring model and sets only the
link: delay 23 us (the two ring steps cross it, giving the 46 us floor) and rate
108 Gbps (fitted to the 8 MiB point). Across all 1,760 measured AllReduce sizes,
ns-3 is then within 10% of the measurement for 94% of them (median error 6%).
The exception is a band from about 128 KiB to 1.25 MiB, where the measured curve
has a step that a rate and a delay cannot follow, and ns-3 reads 20 to 40% low.

| bytes | measured | ns-3, `pcie-a100-2` | error |
|---|---|---|---|
| 2 KiB | 46.6 us | 46.2 us | -1% |
| 1 MiB | 208.9 us | 124.0 us | -41% (inside the step) |
| 2 MiB | 189.4 us | 202.0 us | +7% |
| 4 MiB | 339.5 us | 358.1 us | +5% |
| 8 MiB | 667.1 us | 670.1 us | 0% |
| 16 MiB | 1,261.1 us | 1,294.2 us | +3% |

The measured AllReduce also includes the reduction arithmetic, which ns-3 does
not simulate; for a 2-rank ring it is a small part of the above.

## 2. Serving metrics: profile versus ns-3

Same model, compute profile, scheduler and workload; only the source of the
collective latencies differs.

| workload | backend | TTFT mean | TTFT p95 | inter-token mean | comm. share |
|---|---|---|---|---|---|
| chat | profile | 12.07 ms | 21.57 ms | 6.41 ms | 47% |
| chat | ns-3, `pcie-a100-2` | 11.93 ms | 22.79 ms | 6.10 ms | 45% |
| prefill-heavy | profile | 34.93 ms | 39.61 ms | 6.84 ms | 49% |
| prefill-heavy | ns-3, `pcie-a100-2` | 35.93 ms | 40.54 ms | 6.61 ms | 48% |
| decode-heavy | profile | 12.99 ms | 15.98 ms | 6.63 ms | 46% |
| decode-heavy | ns-3, `pcie-a100-2` | 12.09 ms | 14.62 ms | 6.41 ms | 44% |

The fitted link lands within 1 to 7% of the profiled backend on every mean, and
the share of step time spent on communication agrees within 3 points. Prefill
agrees slightly better than decode: its messages are large, where the fit is
tight, while decode messages sit on the floor, which varies between 40 and
60 us in the measurement. With the 400 Gbps / 500 ns link instead, communication
time is 15 to 30 times too low on every workload, and raising only its bandwidth
recovers almost nothing, because decode collectives are latency-bound.

## 3. Four and eight ranks

A Lonestar6 node has three GPUs, so four and eight ranks cannot be measured
there. DoolyProf profiles the compute of a 4-way or 8-way split on one GPU
(`dooly run --tp N` without `--profile-comm`); ns-3 supplies the collectives on
a ring of the fitted link (`pcie-a100-2.json` with `ranks` set to N). Chat
workload:

| ranks | TTFT mean | TTFT p95 | inter-token mean | comm. share |
|---|---|---|---|---|
| 2 | 11.93 ms | 22.79 ms | 6.10 ms | 45% |
| 4 | 20.95 ms | 34.57 ms | 11.32 ms | 72% |
| 8 | 35.84 ms | 52.85 ms | 21.77 ms | 87% |

For a model this small, more ranks only add communication. These are
predictions; there was no hardware to check them against.

## 4. Link rate, queues, topology and rank order

`python -m doolysim.tools.network_sweep` runs every collective over message
sizes, 2/4/8 ranks, link rates, queue sizes, three 8-rank topologies and two
rank orders. With no contention, every case is within 0.03% of the analytical
ring model. A 16 MiB AllReduce on 8 ranks:

| case | time | vs. contention-free model |
|---|---|---|
| ring, 400 / 200 / 100 Gbps | 597 / 1,187 / 2,366 us | 1.00 |
| ring, 400 Gbps, 64 KiB queues | 597 us | 1.00 |
| star (one switch) | 605 us | 1.00 |
| `two-switch-8`, ranks in order | 607 us | 1.00 |
| `two-switch-8`, ring order `0,4,1,5,2,6,3,7` | 2,361 us | 3.85 |

Shrinking the transmit queue changes only the peak queue depth, as expected for
a lossless fabric with one flow per link. On `two-switch-8` in order, two ring
edges cross the inter-switch link, one per direction; in the order
`0,4,1,5,...` every edge does, four flows share each direction, and the switch
buffer fills to 4.16 of 4.19 MB without a drop. The slowdown over the
contention-free model grows with message size: 1.03x at 64 KiB, 2.52x at 1 MiB
and 3.96x at 64 MiB.

## 5. Overhead

See [ns3-overhead.md](ns3-overhead.md). In the serving runs above DoolySim
launched ns-3 at most 91 times while simulating up to 17,768 engine steps,
adding well under a second to each run.
