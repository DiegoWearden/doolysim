"""Sweep the ns-3 collective scenario for the evaluation tables.

Needs only the ``dooly-collective`` binary (no vLLM/GPU).  Each row compares
the packet simulation with the contention-free analytical model and records
the simulator's own wall time and peak memory.

    python -m doolysim.tools.network_sweep --out results/network_sweep.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

from doolysim.network import ns3_runner as r

NET = Path(__file__).resolve().parents[2] / "examples" / "network"
SIZES = [64 << 10, 1 << 20, 16 << 20, 64 << 20]
FIELDS = ["scenario", "topology", "collective", "ranks", "message_bytes", "rate",
          "queue_bytes", "ring_order", "ns3_ns", "analytical_ns", "ratio",
          "max_queue_bytes", "max_buffer_bytes", "wall_time_ms", "peak_rss_kb"]


def _variant(base: Path, rate: str | None, queue: int | None, tmp: Path) -> Path:
    """Copy of a topology with default link rate / queue size overridden."""
    topo = json.loads(base.read_text())
    if rate:
        topo["defaults"]["rate"] = rate
    if queue:
        topo["defaults"]["queue_bytes"] = queue
    for link in topo.get("links", []):
        if rate:
            link.pop("rate", None)
    out = tmp / f"{base.stem}-{rate or 'def'}-{queue or 'def'}.json"
    out.write_text(json.dumps(topo))
    return out


def _row(scenario, topo, collective, size, *, ranks=0, order=None, rate="", queue="", binary=None):
    res = r.run_collective(topo, collective=collective, message_bytes=size,
                           ranks=ranks, ring_order=order, binary=binary)
    ana = r.analytical_time_ns(topo, collective=collective, message_bytes=size,
                               ranks=ranks, ring_order=order)
    return {
        "scenario": scenario, "topology": res["topology"],
        "collective": collective, "ranks": res["ranks"], "message_bytes": size,
        "rate": rate, "queue_bytes": queue,
        "ring_order": ",".join(map(str, res["ring_order"])),
        "ns3_ns": res["completion_time_ns"], "analytical_ns": round(ana),
        "ratio": round(res["completion_time_ns"] / ana, 4),
        "max_queue_bytes": res["max_queue_bytes"], "max_buffer_bytes": res["max_buffer_bytes"],
        "wall_time_ms": res["wall_time_ms"], "peak_rss_kb": res["peak_rss_kb"],
    }


def run(binary=None, sizes=SIZES):
    rows = []
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        # A. message size x ranks x collective (ideal ring, 400 Gbps)
        for n in (2, 4, 8):
            for coll in ("all_reduce", "all_gather", "reduce_scatter"):
                for s in sizes:
                    rows.append(_row("size-ranks", NET / f"ring-{n}.json", coll, s,
                                     rate="400Gbps", queue=1 << 20, binary=binary))
        # B. link rate x queue size on ring-8 (all_reduce)
        for rate in ("100Gbps", "200Gbps", "400Gbps"):
            for q in (64 << 10, 1 << 20):
                topo = _variant(NET / "ring-8.json", rate, q, tmp)
                for s in sizes:
                    rows.append(_row("rate-queue", topo, "all_reduce", s, rate=rate, queue=q, binary=binary))
        # C. topology comparison, natural ring order, 8 ranks
        for name in ("ring-8", "star-8", "two-switch-8"):
            for s in sizes:
                rows.append(_row("topology", NET / f"{name}.json", "all_reduce", s, binary=binary))
        # D. contention: rank order that crosses the inter-switch link
        low, high = [0, 1, 2, 3, 4, 5, 6, 7], [0, 4, 1, 5, 2, 6, 3, 7]
        for label, order in (("low-contention", low), ("high-contention", high)):
            for s in sizes:
                rows.append(_row(f"contention:{label}", NET / "two-switch-8.json",
                                 "all_reduce", s, order=order, binary=binary))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="results/network_sweep.csv")
    p.add_argument("--ns3-bin", default=None)
    a = p.parse_args(argv)
    rows = run(a.ns3_bin)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
