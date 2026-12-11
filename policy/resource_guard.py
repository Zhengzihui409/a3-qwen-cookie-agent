"""Optional memory guard for shared Linux cgroup-v2 deployments."""
import os
from cgroup_memory import check_worker as _check, may_start, snapshot

def check_admission():
    if os.environ.get("A3_SHARED_CGROUP") == "1" and not may_start(snapshot(),4,48):
        raise RuntimeError("Insufficient shared host or cgroup memory for this simulation")

def check_worker():
    if os.environ.get("A3_SHARED_CGROUP") == "1":
        _check()
