"""Timing on shared hosts: wait for quiet before a measurement, check after.

The one-minute load average lags by minutes and counts the benchmark's own
threads, so it cannot tell whether another job is using the cores *now*.
Between two timed calls the benchmark itself runs one thread, so the number
of runnable threads (`/proc/loadavg`, fourth field) minus one is what other
jobs are running at that moment.

* `wait_quiet()`: block until that count has stayed at or below
  `BENCH_MAX_RUNNING` (default 2) for `BENCH_QUIET_SAMPLES` consecutive
  one-second samples (default 5).
* `quiet_now()`: one short check (three samples) after a measurement; a row
  timed while another job started is re-timed.
* `snapshot()`: the readings recorded with every row; `settings()`: the
  thresholds, recorded in every result file.

A wait longer than `BENCH_MAX_WAIT_S` (default 3600 s) raises `NotQuiet`, so a
job on a host that never goes quiet stops (and releases any GPU claim it
holds) instead of waiting for hours.

On hosts without `/proc/loadavg` every check passes. Set `BENCH_WAIT=0` to
disable the checks.
"""

from __future__ import annotations

import os
import time

ENABLED = os.environ.get("BENCH_WAIT", "1") != "0" and os.path.exists("/proc/loadavg")
MAX_RUNNING = int(os.environ.get("BENCH_MAX_RUNNING", "2"))
SAMPLES = int(os.environ.get("BENCH_QUIET_SAMPLES", "5"))
MAX_WAIT_S = float(os.environ.get("BENCH_MAX_WAIT_S", "3600"))


class NotQuiet(RuntimeError):
    """The host did not become quiet within BENCH_MAX_WAIT_S."""


def settings():
    """The thresholds in force, recorded in every result file."""
    return {"enabled": ENABLED, "max_other_running_threads": MAX_RUNNING, "quiet_samples_s": SAMPLES, "max_wait_s": MAX_WAIT_S}


def _read():
    with open("/proc/loadavg") as fh:
        parts = fh.read().split()
    running = int(parts[3].split("/")[0]) - 1  # minus this process
    return float(parts[0]), max(running, 0)


def others_running():
    if not ENABLED:
        return 0
    return _read()[1]


def wait_quiet(max_running=None, samples=None, log=print):
    """Block until other jobs run at most `max_running` threads for `samples` seconds."""
    if not ENABLED:
        return 0.0
    mr = MAX_RUNNING if max_running is None else max_running
    ns = SAMPLES if samples is None else samples
    t0 = time.time()
    ok = 0
    warned = False
    while ok < ns:
        if others_running() <= mr:
            ok += 1
        else:
            ok = 0
            if time.time() - t0 > MAX_WAIT_S:
                raise NotQuiet(f"host not quiet within {MAX_WAIT_S:.0f} s (other jobs running {others_running()} threads); giving up")
            if not warned and time.time() - t0 > 30:
                log(f"waiting for quiet (other jobs running {others_running()} threads)")
                warned = True
        time.sleep(1.0)
    return time.time() - t0


def quiet_now(max_running=None):
    """Three quick samples: True if no other job was running in any of them."""
    if not ENABLED:
        return True
    mr = MAX_RUNNING if max_running is None else max_running
    for _ in range(3):
        if others_running() > mr:
            return False
        time.sleep(0.2)
    return True


def snapshot():
    if not ENABLED:
        return {}
    load1, running = _read()
    return {"load1": load1, "others_running": running}
