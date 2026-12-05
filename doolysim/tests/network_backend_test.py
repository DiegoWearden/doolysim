"""The DoolySim side of the network backend, tested without ns-3 or vLLM.

Message-size derivation, the profile backend wrapper, the factory, and the
ns-3 adapter driven by a fake runner.  The last test compares the adapter
against the standalone runner and is skipped when the binary is not built.
"""

from pathlib import Path

import pytest

from doolysim.network import ns3_runner as r
from doolysim.network.backend import (CollectiveRequest, CollectiveResult,
                                      ProfileBackend)
from doolysim.network.factory import build_network_backend
from doolysim.network.message_size import (collective_type, derive_message_bytes,
                                           dtype_bytes, workload_value)
from doolysim.network.ns3_backend import Ns3Backend

NET = Path(__file__).resolve().parents[2] / "examples" / "network"


# --------------------------------------------------------------------------
# Message-size derivation (independent of ns-3, as the proposal requires)
# --------------------------------------------------------------------------
@pytest.mark.parametrize("dtype,want", [
    ("bfloat16", 2), ("float16", 2), ("float32", 4), ("float64", 8),
    ("torch.bfloat16", 2), ("float8_e4m3fn", 1), ("int8", 1),
])
def test_dtype_bytes(dtype, want):
    assert dtype_bytes(dtype) == want


def test_unknown_dtype_rejected():
    with pytest.raises(ValueError, match="unknown dtype"):
        dtype_bytes("float128")


@pytest.mark.parametrize("op,want", [
    ("all_reduce", "all_reduce"), ("all_reduce_dim4096_ndims2", "all_reduce"),
    ("all_gather_x", "all_gather"), ("reduce_scatter", "reduce_scatter"),
])
def test_collective_type_from_operation_name(op, want):
    assert collective_type(op) == want


def test_unsupported_collective_rejected():
    with pytest.raises(ValueError, match="unsupported collective"):
        collective_type("broadcast")


def test_workload_value_follows_batch_param():
    assert workload_value("NUM_TOKS", num_tokens=256, num_requests=8) == 256
    assert workload_value("NUM_REQS", num_tokens=256, num_requests=8) == 8
    with pytest.raises(ValueError):
        workload_value("NUM_LAYERS", num_tokens=1, num_requests=1)


def test_message_bytes_is_tokens_times_dim_times_dtype():
    # 256 scheduled tokens x hidden size 4096 x bf16 = 2 MiB per rank
    assert derive_message_bytes("NUM_TOKS", 4096, "bfloat16",
                                num_tokens=256, num_requests=8) == 2_097_152
    # a NUM_REQS collective ignores the token count
    assert derive_message_bytes("NUM_REQS", 4096, "float16",
                                num_tokens=256, num_requests=8) == 8 * 4096 * 2
    assert derive_message_bytes("NUM_TOKS", 4096, "bfloat16",
                                num_tokens=0, num_requests=0) == 0


@pytest.mark.parametrize("dim", [None, 0, -1])
def test_invalid_model_dimension_rejected(dim):
    with pytest.raises(ValueError, match="model_config_dim"):
        derive_message_bytes("NUM_TOKS", dim, "bfloat16", num_tokens=1, num_requests=1)


# --------------------------------------------------------------------------
# Backend interface
# --------------------------------------------------------------------------
def test_profile_backend_wraps_the_existing_lookup():
    seen = []

    def lookup(op_name, dim_param, num_dims, num_elements):
        seen.append((op_name, dim_param, num_dims, num_elements))
        return 0.25                                   # ms, as the predictor returns

    req = CollectiveRequest("all_reduce", 8, 2_097_152, count=36,
                            op_name="all_reduce", dim_param=4096, num_dims=2, num_elements=256)
    res = ProfileBackend(lookup).collective_time(req)
    assert seen == [("all_reduce", 4096, 2, 256)]
    assert res.completion_time_ns == 0.25e6           # ms -> ns
    assert res.count == 36
    assert res.total_time_ns == 36 * 0.25e6           # the caller multiplies invocations


def test_collective_result_defaults():
    res = CollectiveResult(1000.0)
    assert res.count == 1 and res.total_time_ns == 1000.0 and res.stats == {}


# --------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------
def test_factory_profile_means_unchanged_behaviour():
    assert build_network_backend("profile") is None


def test_factory_rejects_bad_choices(tmp_path):
    with pytest.raises(ValueError, match="unknown network backend"):
        build_network_backend("omnet")
    with pytest.raises(ValueError, match="requires --network-config"):
        build_network_backend("ns3")
    with pytest.raises(FileNotFoundError):
        build_network_backend("ns3", str(tmp_path / "nope.json"))
    with pytest.raises(ValueError, match="ranks but tp=8"):
        build_network_backend("ns3", str(NET / "ring-4.json"), tp=8)


def test_factory_builds_ns3_backend():
    b = build_network_backend("ns3", str(NET / "ring-8.json"), tp=8, seed=7, algorithm="ring")
    assert isinstance(b, Ns3Backend)
    assert b.name == "ns3" and b.seed == 7 and b.runs == 0


# --------------------------------------------------------------------------
# ns-3 adapter, with a fake runner
# --------------------------------------------------------------------------
def fake_result(**kw):
    return {"completion_time_ns": 596783, "bytes_transferred": 234881024,
            "max_queue_bytes": 1044956, "wall_time_ms": 1.5, "peak_rss_kb": 14000, **kw}


def test_ns3_backend_passes_the_request_to_the_runner():
    calls = []

    def runner(topology, **kw):
        calls.append((topology, kw))
        return fake_result()

    b = Ns3Backend("topo.json", algorithm="ring", seed=3, binary="/x/dooly-collective", runner=runner)
    res = b.collective_time(CollectiveRequest("all_reduce", 8, 16 << 20, count=4))
    assert calls == [("topo.json", dict(collective="all_reduce", ranks=8, ring_order=None,
                                        message_bytes=16 << 20, algorithm="ring", seed=3,
                                        binary="/x/dooly-collective"))]
    assert res.completion_time_ns == 596783.0 and res.count == 4
    assert res.stats == {"bytes_transferred": 234881024, "max_queue_bytes": 1044956,
                         "wall_time_ms": 1.5, "peak_rss_kb": 14000}
    assert b.runs == 1


def test_ns3_backend_uses_ring_order_when_ranks_are_given():
    calls = []
    b = Ns3Backend("topo.json", runner=lambda t, **kw: (calls.append(kw), fake_result())[1])
    b.collective_time(CollectiveRequest("all_reduce", 4, 1 << 20, ranks=[0, 4, 1, 5]))
    assert calls[0]["ranks"] == 0                     # "every rank in the order"
    assert calls[0]["ring_order"] == (0, 4, 1, 5)


def test_ns3_backend_memoises_per_distinct_collective():
    b = Ns3Backend("topo.json", runner=lambda t, **kw: fake_result())
    a = CollectiveRequest("all_reduce", 8, 1 << 20)
    b.collective_time(a)
    b.collective_time(CollectiveRequest("all_reduce", 8, 1 << 20, count=9, sim_time_ns=12345))
    assert b.runs == 1                                # same key: count and time do not matter
    b.collective_time(CollectiveRequest("all_reduce", 8, 2 << 20))
    b.collective_time(CollectiveRequest("all_gather", 8, 1 << 20))
    b.collective_time(CollectiveRequest("all_reduce", 4, 1 << 20))
    b.collective_time(CollectiveRequest("all_reduce", 8, 1 << 20, ranks=[1, 0, 3, 2, 5, 4, 7, 6]))
    assert b.runs == 5


def test_ns3_backend_propagates_runner_errors():
    def runner(t, **kw):
        raise r.Ns3RunnerError("collective did not complete")
    with pytest.raises(r.Ns3RunnerError):
        Ns3Backend("topo.json", runner=runner).collective_time(CollectiveRequest("all_reduce", 2, 1024))


# --------------------------------------------------------------------------
# Through the adapter versus standalone (needs the binary)
# --------------------------------------------------------------------------
@pytest.mark.skipif(r.find_binary() is None, reason="dooly-collective not built")
def test_adapter_matches_standalone_runner():
    size = 16 << 20
    direct = r.run_collective(NET / "ring-8.json", collective="all_reduce", message_bytes=size)
    via = build_network_backend("ns3", str(NET / "ring-8.json"), tp=8).collective_time(
        CollectiveRequest("all_reduce", 8, size))
    assert via.completion_time_ns == direct["completion_time_ns"] == 596783
    assert via.stats["bytes_transferred"] == direct["bytes_transferred"]
