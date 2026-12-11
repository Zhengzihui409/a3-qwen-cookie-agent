"""shared Linux host shared-account host RAM guard. GPU admission is checked separately."""
import json
import os
from pathlib import Path
import time

GIB = 1 << 30
RETRY = 75
RESERVE = 12 * GIB
_last_check = 0.0


def _number(path):
    value = path.read_text().strip()
    return None if value == "max" else int(value)


def _fields(path):
    return {key: int(value) for key, value in
            (line.split() for line in path.read_text().splitlines())}


def snapshot():
    root = Path("/sys/fs/cgroup")
    rel = next(s[3:] for s in Path("/proc/self/cgroup").read_text().splitlines() if s.startswith("0::"))
    node = root / rel.lstrip("/")
    limits = []
    for parent in (node, *node.parents):
        if parent == root:
            break
        if not (parent / "memory.max").is_file():
            continue
        high = _number(parent / "memory.high")
        hard = _number(parent / "memory.max")
        finite = [n for n in (high, hard) if n is not None]
        if not finite:
            continue
        usage = _number(parent / "memory.current")
        stat = _fields(parent / "memory.stat")
        # Count at least half the clean inactive file cache against the budget.
        clean = min(stat.get("inactive_file", 0),
                    max(0, stat.get("file", 0) - stat.get("file_dirty", 0) - stat.get("file_writeback", 0)))
        conservative_usage = max(0, usage - clean // 2)
        limits.append(dict(group=str(parent.relative_to(root)), high=high, hard=hard, current=usage,
                           room=min(finite) - conservative_usage,
                           oom_kill=_fields(parent / "memory.events").get("oom_kill", 0)))
    host = int(next(l.split()[1] for l in Path("/proc/meminfo").read_text().splitlines()
                    if l.startswith("MemAvailable:"))) * 1024
    if not limits:
        raise RuntimeError("No finite account/ancestor cgroup RAM limit found on shared Linux host")
    return dict(host_available=host, limits=limits)


def may_start(state, required_gib, host_floor_gib=0):
    required = required_gib * GIB + RESERVE
    return (state["host_available"] >= max(required, host_floor_gib * GIB) and
            all(level["room"] >= required and
                (level["hard"] is None or level["hard"] - level["current"] >= 6 * GIB)
                for level in state["limits"]))


def check_worker():
    global _last_check
    now = time.monotonic()
    if now - _last_check < 2:
        return
    _last_check = now
    state = snapshot()
    if (state["host_available"] < 6 * GIB or
        any(level["room"] < 6 * GIB or
            (level["hard"] is not None and level["hard"] - level["current"] < 3 * GIB)
            for level in state["limits"])):
        print("Yielding at an operation boundary under host RAM pressure: " + json.dumps(state), flush=True)
        raise SystemExit(RETRY)
