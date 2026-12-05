"""Translate a profiled collective into the bytes it moves.

The latency DB stores, per collective (``model_collective_configs``):

* ``batch_param`` -- ``"NUM_TOKS"`` or ``"NUM_REQS"``: which workload quantity
  the collective's leading dimension follows;
* ``model_config_dim`` -- the model-derived dimension (e.g. hidden size) that
  multiplies it.

``bytes = workload_value * model_config_dim * dtype_bytes``.

Assumption (matches how ``comm_profiler`` records ``coll_op_results.size_bytes``
and what the ns-3 scenario expects): the result is the bytes of the **rank-local
input tensor**.

* ``all_reduce``: the full tensor every rank holds.
* ``reduce_scatter``: the full tensor each rank contributes (before scatter).
* ``all_gather``: each rank's own shard (before gather); the gathered output
  is ``ranks`` times larger.

This module has no ns-3 or DoolySim dependencies.
"""

from __future__ import annotations

NUM_TOKS = "NUM_TOKS"
NUM_REQS = "NUM_REQS"

DTYPE_BYTES = {
    "float64": 8, "int64": 8,
    "float32": 4, "int32": 4,
    "float16": 2, "bfloat16": 2, "int16": 2,
    "float8_e4m3fn": 1, "float8_e5m2": 1, "int8": 1, "uint8": 1, "bool": 1,
}

#: Collective types the network backends understand, by operation-name prefix.
_PREFIXES = (
    ("all_reduce", "all_reduce"),
    ("all_gather", "all_gather"),
    ("reduce_scatter", "reduce_scatter"),
)


def dtype_bytes(dtype: str) -> int:
    """Bytes per element; accepts ``"bfloat16"`` or ``"torch.bfloat16"``."""
    name = str(dtype).split(".")[-1]
    try:
        return DTYPE_BYTES[name]
    except KeyError:
        raise ValueError(f"unknown dtype {dtype!r}") from None


def collective_type(operation_name: str) -> str:
    """Canonical collective for a DB operation name (``all_reduce``, ...)."""
    for prefix, kind in _PREFIXES:
        if operation_name.startswith(prefix):
            return kind
    raise ValueError(f"unsupported collective operation {operation_name!r}")


def workload_value(batch_param: str, num_tokens: int, num_requests: int) -> int:
    if batch_param == NUM_TOKS:
        return num_tokens
    if batch_param == NUM_REQS:
        return num_requests
    raise ValueError(f"unknown batch parameter {batch_param!r}")


def derive_message_bytes(batch_param: str, model_config_dim: int, dtype: str,
                         *, num_tokens: int, num_requests: int) -> int:
    """Rank-local payload bytes for one invocation of a collective."""
    if model_config_dim is None or model_config_dim <= 0:
        raise ValueError(f"invalid model_config_dim {model_config_dim!r}")
    n = workload_value(batch_param, num_tokens, num_requests)
    if n < 0:
        raise ValueError("workload value must be non-negative")
    return int(n) * int(model_config_dim) * dtype_bytes(dtype)
