"""Physical CPU cores of its own for each communication rank's timing thread.

The communication profiler's default ("isolated") timing measures one collective between two
synchronizations, so the time the host takes to launch the call is part of every measurement,
and most of it for small messages. Each rank's main thread spins at full speed while it waits
in the synchronization, and the Linux scheduler sometimes places two ranks' threads on the two
hardware threads of one physical core. Both then run at about half speed, the launch takes
about twice as long, and every collective measured in that window comes out 25-50 us slower
until the load balancer separates the threads, which can take tens of seconds.

``limit_comm_rank()`` prevents this: the ranks of a group on one host split the physical cores
they may use between them, and each rank's timing thread may run only on its own share. Two
ranks can then never share a core, while each thread can still move between the cores of its
share, so the scheduler can take it off a CPU that kernel work or another program wants. (A
thread pinned to one CPU cannot move: it measured a steady 1-4 us slower on a busy host and
picked up bursts of 50 us when another task ran next to it.) Each share prefers idle cores local
to the rank's GPU; a rank left without such a core takes the best free core of any kind, so the
ranks still never share one. Everything is read from the running system, not from a list of machines:

- the CPUs the process may use (``os.sched_getaffinity``, so taskset, cgroup and container
  CPU limits are respected);
- which CPUs share a physical core (``/sys/devices/system/cpu/cpu<N>/topology``);
- which CPUs are local to the GPU (``local_cpulist`` of the GPU's PCI device in sysfs, found
  from the PCI address torch reports for the device);
- how busy each CPU is (two reads of ``/proc/stat``);
- which ranks share a host (the kernel's boot id, the same in every container on one host).

The ranks exchange what they found over the group's CPU process group and all run the same
assignment (``assign_core_sets``), so no rank needs to know the others' GPUs. After the limit is
set, each rank keeps its CPU busy for ``SETTLE_S`` seconds before it measures: a core that was
idle runs at a low clock, and the kernel raises the clock only as the utilization it tracks for
the core rises, over tens of milliseconds (and the thread's own tracked utilization decayed
while it slept to sample CPU use); without this the first ~0.1 s of collectives came out ~45 us
slow. A rank that finds no core left for it is left as it was, with a warning. Without the
information (no sysfs, no ``sched_setaffinity``), each CPU counts as its own core and the GPU
as close to every CPU.

``DOOLY_COMM_PIN_CPUS=0`` turns this off.
"""
import glob
import os
import socket
import sys
import time

IDLE = 0.05          # a CPU busy at most this fraction of the sample counts as idle
SAMPLE_S = 0.2       # how long CPU use is sampled before the cores are chosen
SETTLE_S = 0.5       # how long the thread keeps its CPU busy before measuring


def _say(line):
    # one write per line: the ranks share the log, and print() writes the newline separately
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def enabled():
    return os.environ.get("DOOLY_COMM_PIN_CPUS", "1") != "0"


def parse_cpulist(text):
    """CPU numbers in a kernel cpulist such as ``0-3,8,10-11``."""
    cpus = set()
    for part in (text or "").strip().split(","):
        part = part.strip()
        if not part:
            continue
        lo, _, hi = part.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def format_cpus(cpus):
    """The inverse of ``parse_cpulist``: ``{0, 1, 2, 5}`` -> ``0-2,5``."""
    out, run = [], []
    for c in sorted(cpus or ()):
        if run and c == run[-1] + 1:
            run.append(c)
            continue
        if run:
            out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
        run = [c]
    if run:
        out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
    return ",".join(out)


def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def physical_core(cpu):
    """The CPUs that share ``cpu``'s physical core (its hardware threads), as a sorted tuple."""
    for name in ("core_cpus_list", "thread_siblings_list"):
        text = _read(f"/sys/devices/system/cpu/cpu{cpu}/topology/{name}")
        if text:
            return tuple(sorted(parse_cpulist(text) | {cpu}))
    return (cpu,)


def gpu_local_cpus(device=None):
    """(PCI address, CPUs local to it) for a CUDA device; (address or None, None) when unknown."""
    try:
        import torch
        props = torch.cuda.get_device_properties(
            torch.cuda.current_device() if device is None else device)
        addr = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}"
    except Exception:  # noqa: BLE001 - no torch, no CUDA, or no PCI fields
        return None, None
    for path in sorted(glob.glob(f"/sys/bus/pci/devices/{addr}.*/local_cpulist")):
        cpus = parse_cpulist(_read(path))
        if cpus:
            return addr, cpus
    return addr, None


def _cpu_times():
    out = {}
    try:
        with open("/proc/stat") as f:
            for line in f:
                if line.startswith("cpu") and line[3:4].isdigit():
                    name, *vals = line.split()
                    vals = [int(v) for v in vals[:8]]  # guest time is already in user time
                    out[int(name[3:])] = (sum(vals), vals[3] + (vals[4] if len(vals) > 4 else 0))
    except (OSError, ValueError):
        pass
    return out


def cpu_busy(interval=SAMPLE_S):
    """Fraction of ``interval`` seconds each CPU was busy, from two reads of /proc/stat."""
    before = _cpu_times()
    time.sleep(interval)
    after = _cpu_times()
    busy = {}
    for cpu, (total, idle) in after.items():
        if cpu in before:
            dt, di = total - before[cpu][0], idle - before[cpu][1]
            busy[cpu] = max(0.0, min(1.0, (dt - di) / dt)) if dt > 0 else 0.0
    return busy


def host_id():
    return _read("/proc/sys/kernel/random/boot_id") or socket.gethostname()


def core_preferences(allowed, local, busy, core_of=physical_core):
    """The physical cores this process may run on, best first, as ``[kind, core]`` pairs.

    ``kind`` is ``[busy, remote]``: cores whose hardware threads are all idle come before busy
    ones (a busy sibling slows a rank as much as another rank would), cores local to the GPU
    before others, then the less busy first. Each core is a sorted list of its CPUs."""
    cores = {}
    for cpu in allowed:
        cores.setdefault(core_of(cpu), set()).add(cpu)
    ranked = []
    for core in cores:
        load = [busy.get(c, 0.0) for c in core]
        idle = all(x <= IDLE for x in load)
        near = local is None or bool(set(core) & local)
        ranked.append(((not idle, not near), 0.0 if idle else round(sum(load), 2), core[0], core))
    ranked.sort()
    return [[list(r[0]), list(r[3])] for r in ranked]


def assign_core_sets(ranks):
    """Each rank's share of physical cores, from every rank's ``(host, preferences)``.

    Ranks on one host never share a core. In rounds, each rank takes its next core of its best
    kind (``core_preferences``) that no other rank has taken (the rank with the fewest such
    cores first, then in rank order), until no rank finds one; so a share never mixes idle and
    busy, or local and remote cores. A rank left with none then takes its best free core of any
    kind. Every rank runs this on the same input, so they all agree. A rank with no core left
    gets an empty list."""
    best = []
    for _, prefs in ranks:
        prefs = prefs or []
        best.append([tuple(core) for kind, core in prefs if kind == prefs[0][0]])
    shares = [[] for _ in ranks]
    taken = {}
    nexts = [0] * len(ranks)
    order = sorted(range(len(ranks)), key=lambda r: (len(best[r]), r))
    progress = True
    while progress:
        progress = False
        for r in order:
            used = taken.setdefault(ranks[r][0], set())
            while nexts[r] < len(best[r]) and best[r][nexts[r]] in used:
                nexts[r] += 1
            if nexts[r] < len(best[r]):
                used.add(best[r][nexts[r]])
                shares[r].append(best[r][nexts[r]])
                nexts[r] += 1
                progress = True
    for r in order:  # no core of its best kind left: the best free core of any kind
        if shares[r]:
            continue
        used = taken.setdefault(ranks[r][0], set())
        for _, core in ranks[r][1] or []:
            if tuple(core) not in used:
                used.add(tuple(core))
                shares[r].append(tuple(core))
                break
    return shares


class CoreLimit:
    """The calling thread limited to ``cpus``; ``restore()`` gives it back its own mask."""

    def __init__(self, cpus):
        self.cpus = set(cpus)
        self.original = os.sched_getaffinity(0)
        os.sched_setaffinity(0, self.cpus)

    def settle(self, seconds=SETTLE_S):
        """Keep the CPU busy for ``seconds`` so its clock is up before measuring."""
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            pass

    def restore(self):
        os.sched_setaffinity(0, self.original)


def limit_comm_rank(cpu_group, rank, log=_say):
    """Limit this rank's calling thread to physical cores no other rank of ``cpu_group`` on this
    host may use. Every rank of the group must call it (it exchanges the ranks' choices over
    ``cpu_group``). Returns a ``CoreLimit`` (call ``restore()`` when done) or None."""
    import torch.distributed as dist
    mine = None
    if enabled() and hasattr(os, "sched_setaffinity"):
        try:
            allowed = os.sched_getaffinity(0)
            addr, local = gpu_local_cpus()
            if local is not None and not local & allowed:
                local = None
            prefs = core_preferences(allowed, local, cpu_busy())
            mine = (host_id(), prefs, addr, len(local & allowed) if local else None, allowed)
        except Exception as e:  # noqa: BLE001 - still take part in the exchange below
            log(f"[COMM] rank {rank}: CPU topology not readable ({type(e).__name__}: {e}); "
                f"timing thread not limited")
    every = [None] * dist.get_world_size(group=cpu_group)
    dist.all_gather_object(every, mine, group=cpu_group)
    if mine is None:
        return None
    share = assign_core_sets([(m[0], m[1]) if m else (None, None) for m in every])[rank]
    cpus = set().union(*[set(core) for core in share]) & mine[4]
    if not cpus:
        log(f"[COMM] WARNING rank {rank}: no physical core left that no other rank uses "
            f"({len(mine[4])} CPUs allowed); timing thread not limited")
        return None
    limit = CoreLimit(cpus)
    limit.settle()
    kind = {tuple(core): k for k, core in mine[1]}[share[0]]
    what = ("busy when sampled, " if kind[0] else "idle, ") + (
        "not local to GPU" if kind[1] else "local to GPU" if mine[3] else "GPU locality unknown")
    log(f"[COMM] rank {rank}: timing thread limited to {len(share)} physical cores no other rank "
        f"uses, CPUs {format_cpus(cpus)} ({what} {mine[2]}; {len(mine[4])} CPUs allowed)")
    return limit
