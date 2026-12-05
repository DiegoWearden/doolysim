from pathlib import Path
import pytest
from doolysim.network.factory import build_network_backend

NET = Path(__file__).resolve().parents[2] / "examples" / "network"


def test_profile_is_none():
    assert build_network_backend("profile") is None


def test_ns3_builds_and_validates():
    b = build_network_backend("ns3", str(NET / "ring-4.json"), tp=4)
    assert b.name == "ns3"
    with pytest.raises(ValueError):
        build_network_backend("ns3", str(NET / "ring-2.json"), tp=4)
    with pytest.raises(ValueError):
        build_network_backend("ns3")
    with pytest.raises(FileNotFoundError):
        build_network_backend("ns3", "nope.json")
