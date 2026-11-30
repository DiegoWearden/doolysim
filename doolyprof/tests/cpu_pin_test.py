"""The communication profiler gives each rank's timing thread physical CPU cores of its own
(doolyprof/profiler/utils/cpu_pin.py): ranks on one host never share a core, idle cores local
to the GPU come first, and the thread's own CPU mask comes back afterwards.

Runs directly: ``python doolyprof/tests/cpu_pin_test.py``. CPU only; the tests that limit real
threads need Linux and at least two physical cores, and say SKIP otherwise.
"""
import multiprocessing as mp
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from doolyprof.profiler.utils import cpu_pin  # noqa: E402

# Four physical cores of two hardware threads: (0,4) (1,5) (2,6) (3,7).
CORE_OF = {c: (c % 4, c % 4 + 4) for c in range(8)}.get


def test_cpulist_round_trip():
    assert cpu_pin.parse_cpulist("0-3,8,10-11\n") == {0, 1, 2, 3, 8, 10, 11}
    assert cpu_pin.parse_cpulist("") == set()
    assert cpu_pin.format_cpus({0, 1, 2, 5, 7, 8}) == "0-2,5,7-8"
    assert cpu_pin.parse_cpulist(cpu_pin.format_cpus({3, 1, 9, 10})) == {1, 3, 9, 10}


def test_preferences_keep_only_the_best_kind():
    busy = {c: 0.0 for c in range(8)}
    # all idle: the GPU-local cores only
    assert cpu_pin.core_preferences(set(range(8)), {2, 3, 6, 7}, busy, core_of=CORE_OF) == [[2, 6], [3, 7]]
    # another thread spins next to CPU 2: core (2,6) is no longer idle, so only (3,7) is local and idle
    busy[6] = 0.9
    assert cpu_pin.core_preferences(set(range(8)), {2, 3, 6, 7}, busy, core_of=CORE_OF) == [[3, 7]]
    # no local core idle: idle cores elsewhere
    busy[7] = 0.9
    assert cpu_pin.core_preferences(set(range(8)), {2, 3, 6, 7}, busy, core_of=CORE_OF) == [[0, 4], [1, 5]]
    # locality unknown: every idle core
    assert cpu_pin.core_preferences(set(range(8)), None, {}, core_of=CORE_OF) == [[0, 4], [1, 5], [2, 6], [3, 7]]


def test_preferences_respect_allowed_cpus():
    assert cpu_pin.core_preferences({5, 6}, None, {}, core_of=CORE_OF) == [[1, 5], [2, 6]]


def test_ranks_on_one_host_split_the_cores():
    prefs = [[1, 5], [3, 7], [0, 4], [2, 6]]
    got = cpu_pin.assign_core_sets([("host-a", prefs), ("host-a", prefs)])
    assert got == [[(1, 5), (0, 4)], [(3, 7), (2, 6)]], got
    # on another host every core is free again
    got = cpu_pin.assign_core_sets([("host-a", prefs[:2]), ("host-b", prefs[:2])])
    assert got == [[(1, 5), (3, 7)], [(1, 5), (3, 7)]], got


def test_rank_with_fewer_choices_goes_first():
    many = [[1, 5], [3, 7]]
    few = [[1, 5]]  # e.g. a container limited to CPU 5
    got = cpu_pin.assign_core_sets([("h", many), ("h", few)])
    assert got == [[(3, 7)], [(1, 5)]], got


def test_no_core_left_or_no_information():
    one = [[1, 5]]
    got = cpu_pin.assign_core_sets([("h", one), ("h", one), (None, None)])
    assert got == [[(1, 5)], [], []], got


def _linux_cores():
    if not hasattr(os, "sched_setaffinity"):
        return None
    cores = {cpu_pin.physical_core(c) for c in os.sched_getaffinity(0)}
    return cores if len(cores) >= 2 else None


def test_core_limit_restores_the_mask():
    if not _linux_cores():
        print("SKIP test_core_limit_restores_the_mask: needs Linux and 2 physical cores")
        return
    allowed = os.sched_getaffinity(0)
    core = set(cpu_pin.physical_core(min(allowed))) & allowed
    limit = cpu_pin.CoreLimit(core)
    try:
        assert os.sched_getaffinity(0) == core
        limit.settle(0.05)
    finally:
        limit.restore()
    assert os.sched_getaffinity(0) == allowed


def _rank(rank, world, init, q):
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=world)
    lines = []
    limit = cpu_pin.limit_comm_rank(dist.group.WORLD, rank, log=lines.append)
    q.put((rank, sorted(limit.cpus) if limit else None, lines))
    if limit:
        limit.restore()
    dist.destroy_process_group()


def test_two_ranks_get_disjoint_cores():
    if not _linux_cores():
        print("SKIP test_two_ranks_get_disjoint_cores: needs Linux and 2 physical cores")
        return
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    with tempfile.TemporaryDirectory() as tmp:
        init = f"file://{os.path.join(tmp, 'store')}"
        ps = [ctx.Process(target=_rank, args=(r, 2, init, q)) for r in range(2)]
        [p.start() for p in ps]
        got = {r: (cpus, lines) for r, cpus, lines in (q.get(timeout=120) for _ in ps)}
        [p.join() for p in ps]
    assert all(p.exitcode == 0 for p in ps), [p.exitcode for p in ps]
    cores = [{cpu_pin.physical_core(c) for c in got[r][0]} for r in range(2)]
    assert cores[0] and cores[1] and not cores[0] & cores[1], got
    assert all("timing thread limited to" in got[r][1][0] for r in range(2)), got


def test_switch_off():
    os.environ["DOOLY_COMM_PIN_CPUS"] = "0"
    try:
        assert not cpu_pin.enabled()
    finally:
        del os.environ["DOOLY_COMM_PIN_CPUS"]
    assert cpu_pin.enabled()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
