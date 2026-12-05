"""Build a :class:`NetworkBackend` from CLI/config choices."""

from __future__ import annotations

import json
from pathlib import Path


def build_network_backend(name: str, config: str | None = None, *, algorithm: str = "ring",
                          seed: int = 1, binary: str | None = None, tp: int = 1):
    """``profile`` -> ``None`` (DoolySim's profiled lookup, unchanged);
    ``ns3`` -> :class:`Ns3Backend` over the topology file ``config``."""
    if name == "profile":
        return None
    if name != "ns3":
        raise ValueError(f"unknown network backend {name!r}")
    if not config:
        raise ValueError("--network-backend ns3 requires --network-config <topology.json>")
    path = Path(config)
    if not path.is_file():
        raise FileNotFoundError(f"network config not found: {path}")
    topo = json.loads(path.read_text())
    if topo.get("ranks", 0) < tp:
        raise ValueError(f"topology {path.name} has {topo.get('ranks')} ranks but tp={tp}")
    from .ns3_backend import Ns3Backend
    return Ns3Backend(path, algorithm=algorithm, seed=seed, binary=binary)
