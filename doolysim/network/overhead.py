"""Measure what the ns-3 backend costs: wall time and memory per collective.

Runs ``dooly-collective`` over a grid of topologies and message sizes and
reports, per cell, the simulated completion time next to the simulator's
own cost: the ns-3 event loop's wall time (``wall_time_ms`` from the
scenario), the end-to-end time DoolySim waits for the subprocess (launch,
topology load, run, JSON parse), and the peak resident set size.  This is
the "runtime and memory overhead introduced by ns-3" report of the
evaluation plan.

    python -m doolysim.network.overhead                      # table on stdout
    python -m doolysim.network.overhead --md docs/ns3-overhead.md --csv overhead.csv

Topologies are files in ``examples/network``; ``name:0,4,1,5,...`` appends a
ring order (``two-switch-8:0,4,1,5,2,6,3,7`` is the contended case).
"""

from __future__ import annotations

import argparse
import csv
import os
import platform
import statistics
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

from . import ns3_runner as r

NET = Path(__file__).resolve().parents[2] / "examples" / "network"

DEFAULT_TOPOLOGIES = ["ring-2", "ring-4", "ring-8", "star-8", "two-switch-8",
                      "two-switch-8:0,4,1,5,2,6,3,7"]
DEFAULT_SIZES = [64 << 10, 1 << 20, 16 << 20, 64 << 20, 256 << 20]


def parse_topology(spec: str) -> tuple[str, Path, list[int] | None]:
    name, _, order = spec.partition(":")
    path = Path(name) if name.endswith(".json") else NET / f"{name}.json"
    ring_order = [int(x) for x in order.split(",")] if order else None
    label = path.stem + (" (interleaved)" if ring_order else "")
    return label, path, ring_order


def human_bytes(n: int) -> str:
    for unit, div in (("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)):
        if n % div == 0:
            return f"{n // div} {unit}"
    return f"{n} B"


def measure(path: Path, ring_order: list[int] | None, message_bytes: int,
            collective: str, repeat: int) -> dict[str, Any]:
    """Median over ``repeat`` runs of one cell."""
    sim_ms, e2e_ms, rss_kb = [], [], []
    res: dict[str, Any] = {}
    for _ in range(repeat):
        t0 = time.perf_counter()
        res = r.run_collective(path, collective=collective, message_bytes=message_bytes,
                               ring_order=ring_order)
        e2e_ms.append((time.perf_counter() - t0) * 1e3)
        sim_ms.append(float(res["wall_time_ms"]))
        rss_kb.append(int(res["peak_rss_kb"]))
    return {
        "ranks": res["ranks"],
        "steps": res["steps"],
        "packets": res["packets_sent"],
        "completion_ns": res["completion_time_ns"],
        "sim_ms": statistics.median(sim_ms),
        "e2e_ms": statistics.median(e2e_ms),
        "peak_rss_mb": max(rss_kb) / 1024,
    }


def _shown(binary) -> str:
    """The binary's path relative to the repository, so the report carries no home directory."""
    try:
        return str(Path(binary).resolve().relative_to(NET.parents[1]))
    except (TypeError, ValueError):
        return str(binary)


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def markdown(rows: list[dict[str, Any]], collective: str, repeat: int) -> str:
    out = [
        "# ns-3 backend overhead",
        "",
        f"Measured {date.today().isoformat()} on {cpu_model()} with "
        f"`{_shown(r.find_binary())}`; median of {repeat} runs per cell, collective `{collective}`.",
        "",
        "* **sim ms**: wall time of the ns-3 event loop alone (`wall_time_ms` in the result).",
        "* **end-to-end ms**: what DoolySim waits for: process start, topology load, run, JSON parse.",
        "* **packets**: simulated packets, the unit of ns-3 work; **µs/packet** = sim ms / packets.",
        "* **peak RSS**: the scenario process's peak resident memory.",
        "",
        "| topology | message | ranks | steps | packets | simulated µs | sim ms | end-to-end ms | µs/packet | peak RSS MB |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for x in rows:
        out.append(
            f"| {x['topology']} | {human_bytes(x['message_bytes'])} | {x['ranks']} | {x['steps']} | "
            f"{x['packets']:,} | {x['completion_ns'] / 1e3:,.1f} | {x['sim_ms']:.1f} | "
            f"{x['e2e_ms']:.1f} | {1e3 * x['sim_ms'] / max(1, x['packets']):.2f} | {x['peak_rss_mb']:.1f} |")
    fixed = min(x["e2e_ms"] - x["sim_ms"] for x in rows)
    per_pkt = statistics.median(1e3 * x["sim_ms"] / max(1, x["packets"]) for x in rows if x["packets"] >= 1000)
    out += [
        "",
        "## Summary",
        "",
        f"* Fixed cost per run (process start, topology load, output) is about {fixed:.0f} ms.",
        f"* The event loop costs about {per_pkt:.2f} µs per simulated packet, so a collective's cost "
        "grows linearly with `steps x ranks x chunk_bytes / packet_bytes`; larger `packet_bytes` "
        "in the topology file trades packet-level detail for speed.",
        "* DoolySim memoises results per (collective, ranks, bytes, ring order), so a serving "
        "simulation pays each distinct collective once, not once per iteration.",
        "",
    ]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--topology", action="append", dest="topologies",
                    help="name in examples/network or path, optionally :ring,order (repeatable)")
    ap.add_argument("--size", action="append", dest="sizes", type=int,
                    help="message bytes (repeatable)")
    ap.add_argument("--collective", default="all_reduce", choices=sorted(r.COLLECTIVES))
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--csv", type=Path, help="write the raw rows here")
    ap.add_argument("--md", type=Path, help="write the Markdown report here")
    args = ap.parse_args(argv)

    if r.find_binary() is None:
        print("dooly-collective not built; see ns3_backend/README.md", file=sys.stderr)
        return 1
    topologies = args.topologies or DEFAULT_TOPOLOGIES
    sizes = args.sizes or DEFAULT_SIZES

    rows: list[dict[str, Any]] = []
    for spec in topologies:
        label, path, order = parse_topology(spec)
        for size in sizes:
            m = measure(path, order, size, args.collective, args.repeat)
            rows.append({"topology": label, "message_bytes": size, **m})
            print(f"{label:28s} {human_bytes(size):>8s}  packets {m['packets']:>9,}  "
                  f"sim {m['sim_ms']:8.1f} ms  e2e {m['e2e_ms']:8.1f} ms  rss {m['peak_rss_mb']:6.1f} MB",
                  file=sys.stderr, flush=True)

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    report = markdown(rows, args.collective, args.repeat)
    if args.md:
        args.md.write_text(report)
    else:
        print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
