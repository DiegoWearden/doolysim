"""Pluggable network backend: how DoolySim prices a collective.

DoolySim describes one collective invocation as a :class:`CollectiveRequest`
and asks a :class:`NetworkBackend` for its completion time.

Interface version: ``INTERFACE_VERSION``.  Times are nanoseconds.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

INTERFACE_VERSION = 1


@dataclass(frozen=True)
class CollectiveRequest:
    collective: str                 # "all_reduce" | "all_gather" | "reduce_scatter"
    tp_degree: int                  # number of participating ranks
    message_bytes: int              # rank-local payload (see message_size.py)
    count: int = 1                  # invocations in this iteration
    sim_time_ns: int = 0            # current simulated time
    ranks: Optional[Sequence[int]] = None  # participating rank ids, ring order
    # Profile-backend key (DB identity of the collective) plus the workload
    # value it was derived from; ignored by packet-level backends.
    op_name: Optional[str] = None
    dim_param: Optional[int] = None
    num_dims: Optional[int] = None
    num_elements: Optional[int] = None


@dataclass(frozen=True)
class CollectiveResult:
    completion_time_ns: float       # for ONE invocation
    count: int = 1
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def total_time_ns(self) -> float:
        return self.completion_time_ns * self.count


class NetworkBackend(ABC):
    name = "abstract"

    @abstractmethod
    def collective_time(self, req: CollectiveRequest) -> CollectiveResult:
        """Completion time of one invocation of ``req`` (``req.count`` is
        carried through, not multiplied in)."""


class ProfileBackend(NetworkBackend):
    """Profiled-latency lookup: the existing behaviour, unchanged.

    ``lookup(op_name, dim_param, num_dims, num_elements) -> ms`` is the
    regression-model query DoolySim already performs
    (``SimulationPredictor._estimate_collective_latency``).
    """
    name = "profile"

    def __init__(self, lookup: Callable[[str, Optional[int], Optional[int], int], float]):
        self._lookup = lookup

    def collective_time(self, req: CollectiveRequest) -> CollectiveResult:
        ms = self._lookup(req.op_name, req.dim_param, req.num_dims, req.num_elements)
        return CollectiveResult(ms * 1e6, req.count)
