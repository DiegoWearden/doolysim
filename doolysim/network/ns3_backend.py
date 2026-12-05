"""ns-3 backed :class:`NetworkBackend` (one ``dooly-collective`` run per distinct
collective, memoised)."""

from __future__ import annotations

from . import ns3_runner
from .backend import CollectiveRequest, CollectiveResult, NetworkBackend


class Ns3Backend(NetworkBackend):
    name = "ns3"

    def __init__(self, topology_config, *, algorithm: str = "ring", seed: int = 1,
                 binary=None, runner=None):
        self.topology_config = topology_config
        self.algorithm = algorithm
        self.seed = seed
        self.binary = binary
        self._runner = runner or ns3_runner.run_collective
        # Each scenario starts on an idle network, so the result depends only
        # on these fields, not on sim time; see docs for the sync model.
        self._cache: dict[tuple, dict] = {}
        self.runs = 0

    def collective_time(self, req: CollectiveRequest) -> CollectiveResult:
        order = tuple(req.ranks) if req.ranks else None
        key = (req.collective, req.tp_degree, req.message_bytes, order)
        res = self._cache.get(key)
        if res is None:
            res = self._runner(
                self.topology_config,
                collective=req.collective,
                ranks=0 if order else req.tp_degree,
                ring_order=order,
                message_bytes=req.message_bytes,
                algorithm=self.algorithm,
                seed=self.seed,
                binary=self.binary,
            )
            self._cache[key] = res
            self.runs += 1
        stats = {k: res[k] for k in ("bytes_transferred", "max_queue_bytes",
                                     "wall_time_ms", "peak_rss_kb") if k in res}
        return CollectiveResult(float(res["completion_time_ns"]), req.count, stats)
