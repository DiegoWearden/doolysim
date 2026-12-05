"""SimulationPredictor's collective path through a network backend, and
Ns3Backend vs the standalone runner.  torch is stubbed when absent so these run
without vLLM/GPU."""

import sys
import types
from pathlib import Path
from unittest import mock

import pytest

from doolysim.network import CollectiveRequest, NetworkBackend, CollectiveResult
from doolysim.network import ns3_runner as r
from doolysim.network.ns3_backend import Ns3Backend

NET = Path(__file__).resolve().parents[2] / "examples" / "network"


def _predictor_cls():
    # Heavy deps are only needed to import the module, not for the collective
    # path under test; stub whichever are missing.
    import importlib.util
    for name in ("torch", "numpy", "attr", "vllm", "vllm.v1", "vllm.v1.request",
                 "vllm.sampling_params", "vllm.v1.outputs"):
        top = name.split(".")[0]
        if top not in sys.modules and importlib.util.find_spec(top) is None:
            sys.modules.setdefault(name, mock.MagicMock())
        elif top in sys.modules and isinstance(sys.modules[top], mock.MagicMock):
            sys.modules.setdefault(name, mock.MagicMock())
    try:
        from doolysim.core.simulation_predictor import SimulationPredictor
    except Exception as e:
        pytest.skip(f"SimulationPredictor not importable here: {e}")
    return SimulationPredictor


class Recorder(NetworkBackend):
    def __init__(self):
        self.reqs = []

    def collective_time(self, req):
        self.reqs.append(req)
        return CollectiveResult(2_500_000.0, req.count)


def _bare(backend, tp=4, dtype="bfloat16"):
    cls = _predictor_cls()
    p = object.__new__(cls)
    p.network_backend, p.tp_size, p.dtype_name = backend, tp, dtype
    p.collective_configs = {
        ("all_reduce", None, 2): {"batch_param": "NUM_TOKS", "model_config_dim": 4096},
        ("all_gather", 0, 2): {"batch_param": "NUM_REQS", "model_config_dim": 128256},
    }
    return p


def test_predictor_converts_to_bytes_and_ms():
    rec = Recorder()
    p = _bare(rec)
    ms = p._estimate_collective_latency("all_reduce", None, 2, 2048)
    assert ms == 2.5
    q = rec.reqs[0]
    assert (q.collective, q.tp_degree, q.message_bytes) == ("all_reduce", 4, 2048 * 4096 * 2)


def test_predictor_uses_request_count_for_num_reqs():
    rec = Recorder()
    _bare(rec, dtype="float32")._estimate_collective_latency("all_gather", 0, 2, 3)
    assert rec.reqs[0].message_bytes == 3 * 128256 * 4
    assert rec.reqs[0].collective == "all_gather"


@pytest.mark.skipif(r.find_binary() is None, reason="dooly-collective not built")
@pytest.mark.parametrize("collective", ["all_reduce", "all_gather", "reduce_scatter"])
def test_ns3_backend_matches_standalone_runner(collective):
    topo = NET / "ring-4.json"
    size = 1 << 20
    want = r.run_collective(topo, collective=collective, ranks=4, message_bytes=size)
    got = Ns3Backend(topo).collective_time(
        CollectiveRequest(collective, 4, size, count=3))
    assert got.completion_time_ns == want["completion_time_ns"]
    assert got.stats["max_queue_bytes"] == want["max_queue_bytes"]
    assert got.total_time_ns == 3 * want["completion_time_ns"]


@pytest.mark.skipif(r.find_binary() is None, reason="dooly-collective not built")
def test_slower_topology_slows_step_comm_time():
    req = CollectiveRequest("all_reduce", 4, 1 << 22)
    fast = Ns3Backend(NET / "ring-4.json").collective_time(req).completion_time_ns
    slow = Ns3Backend(NET / "ring-4-slow-link.json").collective_time(req).completion_time_ns
    assert slow > fast
