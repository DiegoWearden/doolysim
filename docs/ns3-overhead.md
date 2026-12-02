# ns-3 backend overhead

Measured 2026-12-01 on 12th Gen Intel(R) Core(TM) i7-1255U with `/home/diego/Desktop/doolysim/ns3_backend/build/dooly-collective`; median of 3 runs per cell, collective `all_reduce`.

* **sim ms**: wall time of the ns-3 event loop alone (`wall_time_ms` in the result).
* **end-to-end ms**: what DoolySim waits for: process start, topology load, run, JSON parse.
* **packets**: simulated packets, the unit of ns-3 work; **µs/packet** = sim ms / packets.
* **peak RSS**: the scenario process's peak resident memory.

| topology | message | ranks | steps | packets | simulated µs | sim ms | end-to-end ms | µs/packet | peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| ring-2 | 64 KiB | 2 | 2 | 32 | 2.3 | 0.2 | 3.8 | 5.02 | 16.4 |
| ring-2 | 1 MiB | 2 | 2 | 512 | 22.1 | 2.0 | 6.0 | 3.93 | 16.4 |
| ring-2 | 16 MiB | 2 | 2 | 8,192 | 338.0 | 13.1 | 17.3 | 1.60 | 16.4 |
| ring-2 | 64 MiB | 2 | 2 | 32,768 | 1,349.1 | 48.7 | 52.3 | 1.49 | 16.4 |
| ring-2 | 256 MiB | 2 | 2 | 131,072 | 5,393.3 | 193.1 | 196.4 | 1.47 | 16.4 |
| ring-4 | 64 KiB | 4 | 6 | 96 | 5.0 | 0.3 | 5.2 | 2.78 | 16.4 |
| ring-4 | 1 MiB | 4 | 6 | 1,536 | 34.6 | 3.7 | 8.0 | 2.38 | 16.4 |
| ring-4 | 16 MiB | 4 | 6 | 24,576 | 508.5 | 39.6 | 44.0 | 1.61 | 16.4 |
| ring-4 | 64 MiB | 4 | 6 | 98,304 | 2,025.1 | 148.7 | 153.8 | 1.51 | 16.4 |
| ring-4 | 256 MiB | 4 | 6 | 393,216 | 8,091.5 | 603.1 | 606.9 | 1.53 | 16.4 |
| ring-8 | 64 KiB | 8 | 14 | 224 | 9.3 | 0.8 | 5.4 | 3.76 | 16.4 |
| ring-8 | 1 MiB | 8 | 14 | 3,584 | 43.9 | 9.2 | 14.1 | 2.57 | 16.4 |
| ring-8 | 16 MiB | 8 | 14 | 57,344 | 596.8 | 95.3 | 100.6 | 1.66 | 16.4 |
| ring-8 | 64 MiB | 8 | 14 | 229,376 | 2,366.1 | 381.7 | 387.1 | 1.66 | 16.4 |
| ring-8 | 256 MiB | 8 | 14 | 917,504 | 9,443.5 | 1528.0 | 1532.4 | 1.67 | 16.4 |
| star-8 | 64 KiB | 8 | 14 | 448 | 17.5 | 2.6 | 7.6 | 5.82 | 16.4 |
| star-8 | 1 MiB | 8 | 14 | 7,168 | 52.0 | 18.9 | 22.9 | 2.64 | 16.4 |
| star-8 | 16 MiB | 8 | 14 | 114,688 | 604.9 | 278.8 | 282.7 | 2.43 | 16.4 |
| star-8 | 64 MiB | 8 | 14 | 458,752 | 2,374.3 | 1131.7 | 1137.3 | 2.47 | 16.4 |
| star-8 | 256 MiB | 8 | 14 | 1,835,008 | 9,451.7 | 4549.5 | 4553.4 | 2.48 | 16.4 |
| two-switch-8 | 64 KiB | 8 | 14 | 504 | 19.8 | 1.4 | 7.0 | 2.71 | 16.4 |
| two-switch-8 | 1 MiB | 8 | 14 | 8,064 | 54.3 | 20.1 | 25.3 | 2.50 | 16.4 |
| two-switch-8 | 16 MiB | 8 | 14 | 129,024 | 607.3 | 312.8 | 317.2 | 2.42 | 16.4 |
| two-switch-8 | 64 MiB | 8 | 14 | 516,096 | 2,376.6 | 1242.1 | 1247.0 | 2.41 | 16.4 |
| two-switch-8 | 256 MiB | 8 | 14 | 2,064,384 | 9,454.0 | 5012.1 | 5018.0 | 2.43 | 16.4 |
| two-switch-8 (interleaved) | 64 KiB | 8 | 14 | 672 | 26.3 | 1.5 | 5.5 | 2.27 | 16.4 |
| two-switch-8 (interleaved) | 1 MiB | 8 | 14 | 10,752 | 151.5 | 25.1 | 29.9 | 2.34 | 16.4 |
| two-switch-8 (interleaved) | 16 MiB | 8 | 14 | 172,032 | 2,360.8 | 393.1 | 397.5 | 2.29 | 16.4 |
| two-switch-8 (interleaved) | 64 MiB | 8 | 14 | 688,128 | 9,439.9 | 1568.1 | 1572.8 | 2.28 | 16.4 |
| two-switch-8 (interleaved) | 256 MiB | 8 | 14 | 2,752,512 | 37,749.4 | 6284.4 | 6290.1 | 2.28 | 16.4 |

## Summary

* Fixed cost per run (process start, topology load, output) is about 3 ms.
* The event loop costs about 2.29 µs per simulated packet, so a collective's cost grows linearly with `steps x ranks x chunk_bytes / packet_bytes`; larger `packet_bytes` in the topology file trades packet-level detail for speed.
* DoolySim memoises results per (collective, ranks, bytes, ring order), so a serving simulation pays each distinct collective once, not once per iteration.
