"""Restart jobs that the gateway stopped because the API allowance ran out.

Jobs started before the backup key was added (GB_LLM_API_KEY_BACKUP in .env) stop with an AccessError
when the first key reaches its usage limit. Every job saves after each step or answer, so starting the
same command again continues it; the new process reads .env again and moves to the backup key.

    setsid nohup python3 -u scripts/quota_watch.py jobs.json > watch.log 2>&1 &

jobs.json: [{"name", "pid", "cmd": [...], "cwd", "log", "env": {...}}]
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

STOP_MARKS = ("AccessError", "stopped:", "training stopped", "RateLimited", "NetworkDown")


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # a finished child of nobody stays a zombie only briefly; treat zombies as gone
    try:
        with open(f"/proc/{pid}/stat") as handle:
            return handle.read().split(")")[-1].split()[0] != "Z"
    except OSError:
        return False


def tail(path: str, size: int = 4000) -> str:
    try:
        with open(path, "rb") as handle:
            handle.seek(0, 2)
            handle.seek(max(0, handle.tell() - size))
            return handle.read().decode("utf-8", "replace")
    except OSError:
        return ""


def main() -> None:
    jobs = json.load(open(sys.argv[1]))
    restarts = {job["name"]: 0 for job in jobs}
    while jobs:
        time.sleep(120)
        for job in list(jobs):
            if alive(job["pid"]):
                continue
            text = tail(job["log"])
            stamp = time.strftime("%F %T")
            if not any(mark in text for mark in STOP_MARKS):
                print(f"{stamp} {job['name']}: ended (no stop by the gateway); no longer watched", flush=True)
                jobs.remove(job)
                continue
            if restarts[job["name"]] >= 2:
                print(f"{stamp} {job['name']}: stopped again after {restarts[job['name']]} restarts; left stopped",
                      flush=True)
                jobs.remove(job)
                continue
            restarts[job["name"]] += 1
            with open(job["log"], "a") as log:
                log.write(f"\n=== {stamp} restarted by quota_watch (stopped by the gateway)\n")
                process = subprocess.Popen(job["cmd"], cwd=job["cwd"], stdout=log, stderr=subprocess.STDOUT,
                                           env={**os.environ, **job.get("env", {})}, start_new_session=True)
            job["pid"] = process.pid
            print(f"{stamp} {job['name']}: restarted as pid {process.pid}", flush=True)
    print(time.strftime("%F %T"), "nothing left to watch", flush=True)


if __name__ == "__main__":
    main()
