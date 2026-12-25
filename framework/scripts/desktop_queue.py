"""The request queue of `--llm claude-desktop` (see DesktopQueueLLM in evore/llm.py).

  python3 scripts/desktop_queue.py pending            waiting requests that were not handed out yet; marks them as handed out
  python3 scripts/desktop_queue.py pending --stale 20 also those handed out more than 20 minutes ago and still unanswered
  python3 scripts/desktop_queue.py status             counts
  python3 scripts/desktop_queue.py audit <folder>     check the subagent records in <folder> (…/<session>/subagents):
                                                      every subagent may read one request file and write its answer file,
                                                      nothing else; answers of subagents that did more are deleted with --delete
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUEUE = ROOT / ".cache" / "desktop_queue"


def requests():
    return sorted(QUEUE.glob("*.request.md"), key=lambda p: p.stat().st_mtime)


def key_of(path: Path) -> str:
    return path.name.split(".")[0]


def cmd_pending(args) -> int:
    now = time.time()
    out = []
    for request in requests():
        key = key_of(request)
        if (QUEUE / f"{key}.answer.txt").is_file():
            continue
        sent = QUEUE / f"{key}.sent"
        if sent.is_file() and not (args.stale and now - sent.stat().st_mtime > args.stale * 60):
            continue
        meta = json.loads((QUEUE / f"{key}.meta.json").read_text()) if (QUEUE / f"{key}.meta.json").is_file() else {}
        if args.limit and len(out) >= args.limit:
            break
        out.append((key, meta.get("role", "?"), meta.get("chars", 0), "again" if sent.is_file() else "new"))
        if not args.peek:
            sent.write_text(str(now))
    for key, role, chars, kind in out:
        print(key, role, chars, kind)
    print(f"# {len(out)} to hand out; folder {QUEUE}", file=sys.stderr)
    return 0


def cmd_status(args) -> int:
    all_requests = requests()
    answered = [r for r in all_requests if (QUEUE / f"{key_of(r)}.answer.txt").is_file()]
    waiting = [r for r in all_requests if r not in answered]
    sent = [r for r in waiting if (QUEUE / f"{key_of(r)}.sent").is_file()]
    print(f"requests {len(all_requests)}, answered {len(answered)}, waiting {len(waiting)} "
          f"(handed out {len(sent)}, not yet {len(waiting) - len(sent)})")
    now = time.time()
    for r in sent:
        age = now - (QUEUE / f"{key_of(r)}.sent").stat().st_mtime
        if age > 600:
            print(f"  {key_of(r)} handed out {age / 60:.0f} min ago, no answer")
    return 0


_parsed: dict = {}


def blocked(key: str, since: float) -> tuple[int, float]:
    """How many finished subagents read this request since `since` and were stopped by the safety classifier
    before they wrote the answer, and when the last of them ended. Such a subagent leaves no answer file, so the
    training would wait for it for ever; `wait` counts these tries and gives the request up after the second
    (together with the answers DesktopQueueLLM rejected), which the training then counts as a failed call."""
    place = QUEUE / "RECORDS"
    if not place.is_file():
        return 0, 0.0
    folder, answer = Path(place.read_text(encoding="utf-8").strip()), str(QUEUE / f"{key}.answer.txt")
    count, last, now = 0, 0.0, time.time()
    for entry in os.scandir(folder):
        if not entry.name.endswith(".jsonl") or entry.stat().st_mtime < since:
            continue
        modified = entry.stat().st_mtime
        known = _parsed.get(entry.name)
        if not known or known[0] != modified:
            raw = Path(entry.path).read_text(encoding="utf-8", errors="replace")
            first = raw[:4000]
            found = first.split("desktop_queue/", 1)[1][:20] if "desktop_queue/" in first else ""
            wrote = "successfully at: " + str(QUEUE / f"{found}.answer.txt") in raw or \
                    str(QUEUE / f"{found}.answer.txt") + " has been updated" in raw
            known = (modified, found, wrote, "stopped by a safety classifier" in raw,
                     "Report delivered to your caller" in raw)
            _parsed[entry.name] = known
        _, found, wrote, stopped, ended = known
        if found == key and stopped and not wrote and (ended or now - modified > 120):
            count, last = count + 1, max(last, modified)
    return count, last


def cmd_wait(args) -> int:
    """Block until requests wait to be handed out (then list and mark them, like `pending`), until no evore
    process is left (prints FINISHED), or until --seconds have passed (prints NOTHING YET)."""
    import subprocess
    deadline = time.time() + args.seconds
    while time.time() < deadline:
        if (QUEUE / "STOP").is_file():
            print("FINISHED (queue stopped)")
            return 0
        def due(r):     # not handed out yet, or handed out a while ago and still without an answer
            sent = QUEUE / f"{key_of(r)}.sent"      # (a subagent stopped by the safety classifier writes nothing)
            if not sent.is_file():
                return True
            meta = QUEUE / f"{key_of(r)}.meta.json"
            role = json.loads(meta.read_text()).get("role", "") if meta.is_file() else ""
            return time.time() - sent.stat().st_mtime > (240 if role.startswith("extractor") else 600)
        waiting = [r for r in requests() if not (QUEUE / f"{key_of(r)}.answer.txt").is_file()]
        given_up = set()
        for r in waiting:               # handed out a while ago and still nothing: stopped by the classifier?
            key = key_of(r)
            sent = QUEUE / f"{key}.sent"
            if (QUEUE / f"{key}.failed").is_file():
                given_up.add(key)
                continue
            if not sent.is_file() or time.time() - sent.stat().st_mtime < 60:
                continue
            stopped, last = blocked(key, r.stat().st_mtime - 5)
            rejected_file = QUEUE / f"{key}.rejected"
            rejected = len(rejected_file.read_text(encoding="utf-8").split()) if rejected_file.is_file() else 0
            if stopped and stopped + rejected >= 2:
                (QUEUE / f"{key}.failed").write_text(
                    f"stopped by the safety classifier before an answer was written, {stopped} times; "
                    f"{rejected} answers rejected", encoding="utf-8")
                given_up.add(key)
            elif stopped and last > sent.stat().st_mtime:
                sent.unlink(missing_ok=True)        # that try is over: hand it out again now
        fresh = [r for r in waiting if key_of(r) not in given_up and due(r)]
        if fresh:
            time.sleep(4)                       # let the rest of the batch arrive
            for r in fresh:                     # the due ones count as not handed out
                (QUEUE / f"{key_of(r)}.sent").unlink(missing_ok=True)
            args.stale, args.peek = 0, False
            return cmd_pending(args)
        running = subprocess.run(["pgrep", "-f", "run_(one|all)[.]sh|-m evore (train|eval)"], capture_output=True, text=True).stdout
        if not running.strip():
            waiting = [r for r in requests() if not (QUEUE / f"{key_of(r)}.answer.txt").is_file()]
            print("FINISHED" if not waiting else f"FINISHED (no evore process; {len(waiting)} requests unanswered)")
            return 0
        time.sleep(3)
    print("NOTHING YET")
    return 0


def tool_calls(record: Path):
    """(tool name, input) of every tool call in one subagent record, and its token counts."""
    calls, tokens, model = [], {"input": 0, "output": 0}, ""
    for line in record.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        message = row.get("message") or {}
        if row.get("type") != "assistant" or not isinstance(message.get("content"), list):
            continue
        model = message.get("model") or model
        usage = message.get("usage") or {}
        tokens["input"] += sum(int(usage.get(k) or 0) for k in
                               ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        tokens["output"] += int(usage.get("output_tokens") or 0)
        for part in message["content"]:
            if isinstance(part, dict) and part.get("type") in ("tool_use", "server_tool_use"):
                calls.append((part.get("name"), part.get("input") or {}))
    return calls, tokens, model


def cmd_audit(args) -> int:
    folder = Path(args.folder)
    bad, good, models, total = [], 0, {}, {"input": 0, "output": 0}
    seen = set()
    for record in sorted(folder.glob("agent-*.jsonl")):
        calls, tokens, model = tool_calls(record)
        paths = [str(i.get("file_path", "")) for _, i in calls]
        if not any(str(QUEUE) in p for p in paths):
            continue                                    # a subagent that had nothing to do with the queue
        reads = [p for (n, _), p in zip(calls, paths) if n == "Read"]
        writes = [p for (n, _), p in zip(calls, paths) if n == "Write"]
        others = [n for n, _ in calls if n not in ("Read", "Write", "SubagentHandback")]   # the last one is how a subagent hands in its final word
        keys = {Path(p).name.split(".")[0] for p in reads + writes}
        problem = ""
        if others:
            problem = f"other tools: {others}"
        elif len(keys) != 1:
            problem = f"touched more than one request: {sorted(keys)}"
        elif any(not p.endswith(".request.md") or Path(p).parent != QUEUE for p in reads):
            problem = f"read something else: {reads}"
        elif any(not p.endswith(".answer.txt") or Path(p).parent != QUEUE for p in writes):
            problem = f"wrote something else: {writes}"
        elif len(reads) != 1 or len(writes) != 1:
            problem = f"{len(reads)} reads, {len(writes)} writes"
        for key in keys:
            seen.add(key)
        meta_file = record.with_suffix(".meta.json")
        effort = json.loads(meta_file.read_text()).get("effort", "?") if meta_file.is_file() else "?"
        model = f"{model} / effort {effort}"
        models[model] = models.get(model, 0) + 1
        for k in total:
            total[k] += tokens[k]
        if problem:
            bad.append((record.name, sorted(keys), problem))
            if args.delete and "reads, " not in problem:
                for key in keys:
                    (QUEUE / f"{key}.answer.txt").unlink(missing_ok=True)
                    (QUEUE / f"{key}.sent").unlink(missing_ok=True)
        else:
            good += 1
    answered = {key_of(r) for r in requests() if (QUEUE / f"{key_of(r)}.answer.txt").is_file()}
    print(f"subagent records on the queue: {good + len(bad)}; clean (1 read of the request, 1 write of the answer): {good}")
    print(f"models: {models}; tokens in {total['input']}, out {total['output']}")
    print(f"answers without a subagent record in this folder: {len(answered - seen)}")
    for name, keys, problem in bad:
        print(f"  NOT CLEAN {name} {keys}: {problem}")
    return 1 if bad else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pending")
    p.add_argument("--stale", type=float, default=0, help="minutes after which a handed-out request is listed again")
    p.add_argument("--peek", action="store_true", help="do not mark as handed out")
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=cmd_pending)
    sub.add_parser("status").set_defaults(func=cmd_status)
    p = sub.add_parser("wait")
    p.add_argument("--seconds", type=float, default=500)
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=cmd_wait)
    p = sub.add_parser("audit")
    p.add_argument("folder")
    p.add_argument("--delete", action="store_true")
    p.set_defaults(func=cmd_audit)
    args = parser.parse_args()
    QUEUE.mkdir(parents=True, exist_ok=True)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
