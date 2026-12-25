"""LLM access: an OpenAI-compatible chat client, a prompt cache, usage counters and a mock.

Only the standard library is used. The base model's parameters are never updated;
everything the framework learns is stored in memory (see memory.py).
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import random
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Callable


class LLMError(RuntimeError):
    pass


class StopRun(LLMError):
    """An error that will repeat on every call, so the whole run should stop."""


class BudgetExceeded(StopRun):
    pass


class Truncated(LLMError):
    """The reply was cut off at the output limit. Remembered in the cache: asking the same prompt
    again would cost the full limit once more and most likely end the same way, so callers split
    the request instead."""


class RateLimited(StopRun):
    """The endpoint kept answering "rate limit exceeded" for longer than the run is willing to wait."""


class NetworkDown(StopRun):
    """The endpoint could not be reached for longer than the run is willing to wait."""


class Throttle:
    """Caps requests in flight and adapts the cap to the endpoint's rate limit.

    A rate-limit reply halves the cap and makes every thread pause; each success raises the cap
    again a little (additive increase, multiplicative decrease)."""

    def __init__(self, maximum: int):
        self.maximum = max(1, maximum)
        self.limit = float(self.maximum)
        self.in_flight = 0
        self.resume_at = 0.0
        self.rate_limited = 0
        self._cond = threading.Condition()

    def __enter__(self):
        with self._cond:
            while True:
                wait = self.resume_at - time.time()
                if wait <= 0 and self.in_flight < max(1, int(self.limit)):
                    break
                self._cond.wait(timeout=min(max(wait, 0.2), 5.0))
            self.in_flight += 1
        return self

    def __exit__(self, *exc):
        with self._cond:
            self.in_flight -= 1
            self._cond.notify_all()
        return False

    def success(self):
        with self._cond:
            if self.limit < self.maximum:
                self.limit = min(self.maximum, self.limit + 1.0 / max(1.0, self.limit))
                self._cond.notify_all()

    def slow_down(self, pause: float):
        with self._cond:
            now = time.time()
            if now >= self.resume_at:  # replies to requests sent before the pause do not shrink it again
                self.limit = max(1.0, self.limit / 2)
            self.resume_at = max(self.resume_at, now + pause)
            self.rate_limited += 1


class AccessError(StopRun):
    """The endpoint refused the key, the model or the account balance."""


def load_env_file(path: str | Path) -> bool:
    """Read KEY=VALUE lines into os.environ without overriding variables already set."""
    path = Path(path)
    if not path.is_file():
        return False
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    return True


class Usage:
    """Thread-safe counters, reported per run: calls, tokens and time, split by agent role."""

    def __init__(self):
        self._lock = threading.Lock()
        self.calls = self.cache_hits = self.prompt_tokens = self.completion_tokens = 0
        self.seconds = 0.0
        self.cost = 0.0  # list price in USD, when the endpoint reports it
        self.by_role: dict[str, dict] = {}

    def add(self, role: str, prompt: int = 0, completion: int = 0, seconds: float = 0.0, cached: bool = False,
            cost: float = 0.0):
        with self._lock:
            row = self.by_role.setdefault(role, {"calls": 0, "cache_hits": 0, "prompt_tokens": 0,
                                                 "completion_tokens": 0, "seconds": 0.0})
            if cached:
                self.cache_hits += 1
                row["cache_hits"] += 1
                return
            self.calls += 1
            self.prompt_tokens += prompt
            self.completion_tokens += completion
            self.seconds += seconds
            self.cost += cost
            row["calls"] += 1
            row["prompt_tokens"] += prompt
            row["completion_tokens"] += completion
            row["seconds"] += seconds

    def snapshot(self) -> dict:
        with self._lock:
            return {"calls": self.calls, "cache_hits": self.cache_hits, "prompt_tokens": self.prompt_tokens,
                    "completion_tokens": self.completion_tokens,
                    "total_tokens": self.prompt_tokens + self.completion_tokens,
                    "seconds": round(self.seconds, 2),
                    "cost_usd": round(self.cost, 4),
                    "by_role": {role: dict(row, seconds=round(row["seconds"], 2)) for role, row in self.by_role.items()}}


class Trace:
    """Append-only JSONL log of LLM requests and responses. Never contains API keys or headers."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event: str, **fields):
        if not self.path:
            return
        row = {"time": time.time(), "event": event, **fields}
        with self._lock, open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_json(text: str) -> dict:
    """Parse a model reply into a JSON object, tolerating code fences and surrounding prose."""
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        begin, finish = text.find("{"), text.rfind("}")
        if begin < 0 or finish <= begin:
            raise ValueError("reply contains no JSON object")
        try:
            data = json.loads(text[begin:finish + 1])
        except json.JSONDecodeError as error:
            raise ValueError(f"reply is not valid JSON: {error}") from None
    if not isinstance(data, dict):
        raise ValueError("reply is JSON but not an object")
    return data


class BaseLLM:
    """Shared behaviour: caching, budget, usage, tracing and one JSON repair attempt.

    The cache is keyed by model and prompt. It makes runs reproducible and, during
    learning, makes rule validation cheap: a debug-set prompt that a candidate rule
    does not change is answered from the cache."""

    name = "base"

    def __init__(self, cache_dir: str | Path | None = None, trace: Trace | None = None,
                 max_calls: int | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.trace = trace or Trace()
        self.usage = Usage()
        self.max_calls = max_calls

    # -- cache -----------------------------------------------------------
    def _cache_path(self, key: str) -> Path | None:
        return self.cache_dir / key[:2] / f"{key}.json" if self.cache_dir else None

    def _cache_get(self, key: str) -> dict | None:
        path = self._cache_path(key)
        if path is None or not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))["response"]
        except (OSError, ValueError, KeyError):
            return None

    def _cache_put(self, key: str, role: str, response: dict):
        path = self._cache_path(key)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{threading.get_ident()}.tmp")
        temporary.write_text(json.dumps({"role": role, "response": response}, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, path)

    # -- main entry ------------------------------------------------------
    def complete(self, role: str, system: str, user: str, payload: dict | None = None) -> dict:
        """Return the model's JSON object for one prompt.

        `payload` is the structured form of the same request; only MockLLM reads it."""
        parts = [self.name_for(role), system, user]
        salt = getattr(self, "salt", "")
        if salt:      # a fresh, separately cached answer to the same prompt (keys without a salt are unchanged)
            parts.append(salt)
        key = hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()
        cached = self._cache_get(key)
        limit = int(getattr(self, "max_output_tokens", 0) or 0)
        if isinstance(cached, dict) and cached.get("__truncated__"):
            # Remembered only for the output limit it happened at: with a higher limit the call is made again.
            if int(cached.get("limit") or 0) >= limit:
                self.usage.add(role, cached=True)
                raise Truncated(f"{role}: output truncated (remembered from an earlier call)")
            cached = None
        if cached is not None:
            self.usage.add(role, cached=True)
            return cached
        error: Exception | None = None
        for attempt in range(2):
            if self.max_calls is not None and self.usage.calls >= self.max_calls:
                raise BudgetExceeded(f"LLM call budget of {self.max_calls} reached")
            prompt = user if attempt == 0 else (
                user + "\n\nYour previous reply could not be parsed. Reply with one valid JSON object only.")
            started = time.monotonic()
            try:
                text, prompt_tokens, completion_tokens, cost = self._call(role, system, prompt, payload)
            except Truncated:
                self._cache_put(key, role, {"__truncated__": True, "limit": limit})
                self.trace.emit("llm_truncated", role=role, model=self.name_for(role))
                raise
            self.usage.add(role, prompt_tokens, completion_tokens, time.monotonic() - started, cost=cost)
            try:
                data = parse_json(text)
            except ValueError as parse_error:
                error = parse_error
                self.trace.emit("llm_parse_error", role=role, attempt=attempt + 1, error=str(parse_error),
                                reply=text[:2000])
                continue
            self._cache_put(key, role, data)
            self.trace.emit("llm_call", role=role, model=self.name_for(role), system=system, user=user, response=data,
                            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
            return data
        raise LLMError(f"{role}: {error}")

    def name_for(self, role: str) -> str:
        """What answers this role's prompts; part of the cache key."""
        return self.name

    def _call(self, role: str, system: str, user: str, payload: dict | None) -> tuple[str, int, int, float]:
        raise NotImplementedError


class ChatLLM(BaseLLM):
    """OpenAI-compatible Chat Completions client configured through GB_LLM_* variables."""

    def __init__(self, model: str | None = None, base_url: str | None = None, retries: int = 4, **kwargs):
        super().__init__(**kwargs)
        self.model = model or os.getenv("GB_LLM_MODEL", "")
        if not self.model:
            raise ValueError("Set GB_LLM_MODEL (for example in framework/.env)")
        self._key = os.getenv("GB_LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
        if not self._key:
            raise ValueError("Set GB_LLM_API_KEY (for example in framework/.env)")
        # A second key taken over once the first one reports that its usage limit is reached.
        self._backup_key = os.getenv("GB_LLM_API_KEY_BACKUP", "")
        self._key_lock = threading.Lock()
        self.base_url = (base_url or os.getenv("GB_LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.timeout = float(os.getenv("GB_LLM_TIMEOUT", "120"))
        self.max_output_tokens = int(os.getenv("GB_LLM_MAX_OUTPUT_TOKENS", "4096"))
        self.json_mode = os.getenv("GB_LLM_JSON_MODE", "json_object")
        self.token_param = os.getenv("GB_LLM_TOKEN_PARAM", "max_tokens")
        self.temperature = os.getenv("GB_LLM_TEMPERATURE", "0")
        self.retries = retries
        # Some gateways route by conversation and reject requests without a session id
        # (OpenCode Go: x-opencode-session). One id is used for the whole run.
        self.session_header = os.getenv("GB_LLM_SESSION_HEADER", "")
        self.session_id = str(uuid.uuid4())
        # Extra request fields as JSON, e.g. {"reasoning_effort": "low"} for models that think by default.
        self.extra_body = json.loads(os.getenv("GB_LLM_EXTRA_BODY", "") or "{}")
        # Requests in flight at once, whatever the number of threads asking.
        self._slots = Throttle(int(os.getenv("GB_LLM_MAX_CONCURRENCY", "16")))
        # How long one request keeps retrying while the endpoint answers "rate limit exceeded".
        self.rate_limit_wait = float(os.getenv("GB_LLM_RATE_LIMIT_WAIT", "1800"))
        # How long one request keeps trying while the endpoint cannot be reached at all.
        self.network_wait = float(os.getenv("GB_LLM_NETWORK_WAIT", "3600"))
        # The same for one role only, e.g. GB_LLM_EXTRA_BODY_REFLECTOR: the few calls that write rules
        # may think at length while the many extraction calls do not.
        prefix = "GB_LLM_EXTRA_BODY_"
        self.role_extra_body = {key[len(prefix):].lower(): json.loads(value or "{}")
                                for key, value in os.environ.items() if key.startswith(prefix)}
        self.name = self._name(self.extra_body)

    def _name(self, extra_body: dict) -> str:
        # The extra fields change the replies, so they are part of the cache key.
        return f"chat:{self.model}" + (":" + json.dumps(extra_body, sort_keys=True) if extra_body else "")

    def _extra_for(self, role: str) -> dict:
        return self.role_extra_body.get(role, self.extra_body)

    def name_for(self, role: str) -> str:
        return self._name(self._extra_for(role))

    def _switch_key(self, used_key: str) -> bool:
        """After a usage-limit reply: move to the backup key once. True if the request should be sent again."""
        with self._key_lock:
            if self._key != used_key:        # another thread already switched
                return True
            if not self._backup_key or self._backup_key == used_key:
                return False
            self._key, self._backup_key = self._backup_key, ""
        print("usage limit reached on the first API key; continuing with GB_LLM_API_KEY_BACKUP", flush=True)
        return True

    def _call(self, role: str, system: str, user: str, payload: dict | None) -> tuple[str, int, int, float]:
        body = {"model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                self.token_param: self.max_output_tokens}
        if self.temperature != "":
            body["temperature"] = float(self.temperature)
        if self.json_mode == "json_object":
            body["response_format"] = {"type": "json_object"}
        body.update(self._extra_for(role))
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self._key}",
                   "User-Agent": "gbre/0.1"}
        if self.session_header:
            headers[self.session_header] = self.session_id
        request = urllib.request.Request(
            self.base_url + "/chat/completions", data=json.dumps(body).encode("utf-8"), method="POST",
            headers=headers)
        problem = ""
        attempt = 0          # failures other than rate limiting
        limited = 0          # rate-limit replies in a row
        waited = 0.0
        outages = 0          # failures to reach the endpoint at all, in a row
        offline = 0.0
        while attempt <= self.retries:
            used_key = self._key
            request.add_header("Authorization", f"Bearer {used_key}")
            try:
                with self._slots, urllib.request.urlopen(request, timeout=self.timeout) as response:
                    raw = json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", "replace")[:500]
                problem = f"HTTP {error.code}: {detail}"
                out_of_quota = error.code == 429 and "limit" in detail.lower() and "usage" in detail.lower()
                if (out_of_quota or error.code == 402) and self._switch_key(used_key):
                    continue
                # The account does not allow this model at all (e.g. OpenCode Go: model hosted in a region the
                # organisation has not enabled). Stop the run rather than record empty answers.
                refused = error.code == 400 and "region" in detail.lower()
                if error.code in (401, 402, 403) or out_of_quota or refused:
                    raise AccessError(f"{role}: {problem}") from None
                if error.code == 429:
                    # Too many requests at once: every thread pauses and fewer run side by side.
                    # This is not a failed attempt; the request is repeated until it goes through.
                    limited += 1
                    try:
                        pause = float(error.headers.get("Retry-After") or 0)
                    except (TypeError, ValueError):
                        pause = 0.0
                    pause = min(120.0, max(pause, 5.0 * 2 ** min(limited - 1, 4))) + random.uniform(0, 3)
                    if waited + pause > self.rate_limit_wait:
                        raise RateLimited(f"{role}: still rate limited after waiting {waited:.0f}s ({problem})") from None
                    waited += pause
                    self._slots.slow_down(pause)
                    continue
                if error.code in (408, 409) or error.code >= 500:
                    attempt += 1
                    time.sleep(min(60, 2 ** attempt))
                    continue
                raise LLMError(f"{role}: {problem}") from None
            except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as error:
                # Also covers timeouts, dropped connections and replies that break off half way.
                problem = f"{type(error).__name__}: {error}"
                reason = getattr(error, "reason", error)
                unreachable = isinstance(reason, OSError) and not isinstance(reason, TimeoutError) \
                    and not isinstance(error, http.client.HTTPException)
                if unreachable:
                    # The machine cannot reach the endpoint at all (no route, DNS, refused): that says
                    # nothing about this request, so wait for the network instead of failing the document.
                    if offline >= self.network_wait:
                        raise NetworkDown(f"{role}: endpoint unreachable for {offline:.0f}s ({problem})") from None
                    pause = min(60.0, 5.0 * 2 ** min(outages, 4)) + random.uniform(0, 3)
                    outages += 1
                    offline += pause
                    time.sleep(pause)
                    continue
                attempt += 1
                time.sleep(min(60, 2 ** attempt))
                continue
            limited = 0
            outages, offline = 0, 0.0
            self._slots.success()
            try:
                choice = raw["choices"][0]
                text = choice["message"].get("content") or ""
            except (KeyError, IndexError, TypeError):
                problem = f"unexpected response shape: {str(raw)[:300]}"
                attempt += 1
                time.sleep(min(60, 2 ** attempt))
                continue
            if choice.get("finish_reason") == "length":
                raise Truncated(f"{role}: output truncated at {self.max_output_tokens} tokens")
            usage = raw.get("usage") or {}
            gateway = usage.get("opencode") if isinstance(usage.get("opencode"), dict) else {}
            cost = gateway.get("list_cost") or usage.get("cost") or 0.0
            return (text, int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0),
                    float(cost))
        raise LLMError(f"{role}: giving up after {self.retries + 1} attempts ({problem})")


class ClaudeCodeLLM(BaseLLM):
    """Claude through the local Claude Code command line (`claude -p`), one request per prompt.

    Each request uses a fresh, single-turn call.
      - `--tools ""` gives the model no built-in tool (no shell, no files, no web search, no web fetch);
      - `--strict-mcp-config` without a config loads no MCP server;
      - `--system-prompt` replaces Claude Code's own system prompt with the framework's;
      - `--setting-sources ""`, `--disable-slash-commands` and an empty working folder keep the user's
        settings, skills, CLAUDE.md files and project memory out of the request;
      - `--no-session-persistence` stores no conversation.
    A reply that took more than one turn, or reports a web request or a refused tool call, is rejected.
    The command line must be logged in (`claude auth login`, or /login inside `claude`).

    Settings: EVORE_CLAUDE_MODEL, EVORE_CLAUDE_EFFORT (default medium), EVORE_CLAUDE_EFFORT_FAST (the
    "extractor_fast" fallback, default low), EVORE_CLAUDE_BIN (path of the binary), EVORE_CLAUDE_CONCURRENCY."""

    def __init__(self, model: str | None = None, retries: int = 3, **kwargs):
        super().__init__(**kwargs)
        self.model = model or os.getenv("EVORE_CLAUDE_MODEL", "claude-opus-5-5")
        self.effort = os.getenv("EVORE_CLAUDE_EFFORT", "medium")
        self.fast_effort = os.getenv("EVORE_CLAUDE_EFFORT_FAST", "low")
        self.binary = os.getenv("EVORE_CLAUDE_BIN") or self.find_binary()
        if not self.binary:
            raise ValueError("Claude Code command line not found; set EVORE_CLAUDE_BIN to its path")
        self.timeout = float(os.getenv("GB_LLM_TIMEOUT", "900"))
        self.retries = retries
        self.max_output_tokens = int(os.getenv("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "0") or 0)
        self._slots = Throttle(int(os.getenv("EVORE_CLAUDE_CONCURRENCY", "8")))
        # An empty folder of its own, so that no project file or project memory is picked up.
        self.workdir = Path(os.getenv("EVORE_CLAUDE_CWD") or Path(tempfile.gettempdir()) / "evore-claude-cli-cwd")
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.name = self._name(self.effort)

    @staticmethod
    def find_binary() -> str:
        found = shutil.which("claude")
        if found:
            return found
        bundled = sorted(Path.home().glob(".claude/remote/ccd-cli/*"), key=lambda p: p.stat().st_mtime)
        return str(bundled[-1]) if bundled else ""

    def _name(self, effort: str) -> str:
        return f"claude-cli:{self.model}:{effort}"

    def _effort_for(self, role: str) -> str:
        return self.fast_effort if role.endswith("_fast") else self.effort

    def name_for(self, role: str) -> str:
        return self._name(self._effort_for(role))

    def _call(self, role: str, system: str, user: str, payload: dict | None) -> tuple[str, int, int, float]:
        command = [self.binary, "-p", "--model", self.model, "--effort", self._effort_for(role),
                   "--tools", "", "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence",
                   "--setting-sources", "", "--system-prompt", system, "--output-format", "json"]
        problem = ""
        for attempt in range(self.retries + 1):
            if attempt:
                time.sleep(min(60, 5 * 2 ** attempt) + random.uniform(0, 3))
            try:
                with self._slots:
                    done = subprocess.run(command, input=user, text=True, capture_output=True, cwd=self.workdir,
                                          timeout=self.timeout)
                raw = json.loads(done.stdout)
            except subprocess.TimeoutExpired:
                problem = f"no reply within {self.timeout:.0f}s"
                continue
            except (OSError, ValueError) as error:
                problem = f"{type(error).__name__}: {str(error)[:200]}"
                continue
            text = str(raw.get("result") or "")
            if raw.get("is_error"):
                problem = f"{raw.get('api_error_status') or ''} {text[:300]}".strip()
                low = text.lower()
                if "not logged in" in low or "/login" in low or raw.get("api_error_status") in (401, 403):
                    raise AccessError(f"{role}: the Claude Code command line is not logged in ({problem})")
                if "limit" in low and ("usage" in low or "reached" in low or "reset" in low):
                    raise AccessError(f"{role}: usage limit of the Claude account reached ({problem})")
                continue
            usage = raw.get("usage") or {}
            server_tools = usage.get("server_tool_use") or {}
            if (raw.get("num_turns") or 1) > 1 or raw.get("permission_denials") \
                    or any(int(count or 0) for count in server_tools.values()):
                # must not happen with --tools "": the reply is not used
                raise LLMError(f"{role}: the reply involved a tool or more than one turn "
                               f"(turns {raw.get('num_turns')}, server tools {server_tools})")
            if raw.get("stop_reason") == "max_tokens":
                raise Truncated(f"{role}: output truncated at the output limit")
            self._slots.success()
            prompt_tokens = sum(int(usage.get(key) or 0) for key in
                                ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
            # total_cost_usd is Claude Code's own estimate at API prices; a subscription is not billed by it.
            return text, prompt_tokens, int(usage.get("output_tokens") or 0), float(raw.get("total_cost_usd") or 0.0)
        raise LLMError(f"{role}: giving up after {self.retries + 1} attempts ({problem})")


class DesktopQueueLLM(BaseLLM):
    """Claude of the Claude desktop app, reached through a folder of request files.

    An external worker must read each <id>.request.md in the queue and write only the corresponding
    <id>.answer.txt. Use scripts/desktop_queue.py to check the queue or audit worker records.

    With EVORE_DESKTOP_RECORDS set, every answer is checked against its subagent's record before it is used (see
    _check); an answer that fails is removed and asked once more, and after two failures the call counts as failed.

    Different from a plain API call, and to be said with every result of this route: the subagent runs with the
    desktop app's own system prompt and gets the framework's prompt as the content of a file; token counts are
    not reported back, so usage.json holds call counts and waiting time only.

    Settings: EVORE_DESKTOP_MODEL (name written into results, default claude-opus-5-5), EVORE_DESKTOP_EFFORT
    (default high), EVORE_DESKTOP_QUEUE (folder), EVORE_DESKTOP_TIMEOUT (seconds to wait for one answer)."""

    def __init__(self, model: str | None = None, queue_dir: str | Path | None = None, **kwargs):
        super().__init__(**kwargs)
        self.model = model or os.getenv("EVORE_DESKTOP_MODEL", "claude-opus-5-5")
        self.effort = os.getenv("EVORE_DESKTOP_EFFORT", "high")
        self.queue = Path(os.getenv("EVORE_DESKTOP_QUEUE") or queue_dir or ".cache/desktop_queue")
        self.queue.mkdir(parents=True, exist_ok=True)
        self.timeout = float(os.getenv("EVORE_DESKTOP_TIMEOUT", "14400"))
        self.name = f"claude-desktop-agent:{self.model}:{self.effort}"
        # The folder with the subagents' records (…/<session>/subagents). With it every answer is checked before
        # it is used: see _check. Without it nothing is checked, which is only meant for trying things out.
        records = os.getenv("EVORE_DESKTOP_RECORDS", "")
        self.records = Path(records) if records else None
        if self.records:      # scripts/desktop_queue.py reads this to find the records (see `blocked` there)
            (self.queue / "RECORDS").write_text(str(self.records), encoding="utf-8")
        self._seen: dict[str, tuple[float, dict]] = {}
        self._seen_lock = threading.Lock()

    def _summary(self, record: Path) -> dict:
        """Models, reasoning effort and tool calls of one subagent record (parsed again only when it changed)."""
        modified = record.stat().st_mtime
        with self._seen_lock:
            known = self._seen.get(record.name)
        if known and known[0] == modified:
            return known[1]
        models, calls = set(), []
        for line in record.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            message = row.get("message") if isinstance(row, dict) else None
            if row.get("type") != "assistant" or not isinstance(message, dict) or not isinstance(message.get("content"), list):
                continue
            # "<synthetic>" is not a model: the app writes such a message when a request failed (for example when
            # the account's usage limit was reached after the answer had been written). It carries no tool call.
            if message.get("model") and message["model"] != "<synthetic>":
                models.add(message["model"])
            for part in message["content"]:
                if isinstance(part, dict) and part.get("type") in ("tool_use", "server_tool_use"):
                    calls.append((str(part.get("name")), str((part.get("input") or {}).get("file_path", ""))))
        meta = record.with_suffix(".meta.json")
        try:
            effort = json.loads(meta.read_text(encoding="utf-8")).get("effort", "")
        except (OSError, ValueError):
            effort = ""
        summary = {"models": sorted(models), "calls": calls, "effort": effort}
        with self._seen_lock:
            self._seen[record.name] = (modified, summary)
        return summary

    def _check(self, key: str, ignore: set[str]) -> tuple[str, str]:
        """(record name, problem) for the subagent that wrote this answer; the problem is empty when all is in order.

        Verify the requested model and reasoning effort. Allow only the file operations needed to
        read this request and write its answer."""
        request, answer = str(self.queue / f"{key}.request.md"), str(self.queue / f"{key}.answer.txt")
        deadline = time.monotonic() + 45
        while True:
            found = None
            for record in self.records.glob("agent-*.jsonl"):
                if record.name in ignore:
                    continue
                try:
                    summary = self._summary(record)
                except OSError:
                    continue
                if ("Write", answer) in summary["calls"] and (found is None or record.stat().st_mtime > found[0]):
                    found = (record.stat().st_mtime, record.name, summary)
            if found or time.monotonic() > deadline:
                break
            time.sleep(3)
        if not found:
            return "", "no subagent record of this answer"
        _, name, summary = found
        other = [c for c in summary["calls"] if c not in (("Read", request), ("Write", answer))
                 and c[0] != "SubagentHandback"]       # the hand-back is how a subagent ends, not a tool for the task
        if other:
            return name, f"other tool calls: {other[:4]}"
        if summary["models"] != [self.model]:
            return name, f"answered by {summary['models']}, not only {self.model}"
        if summary["effort"] != self.effort:
            return name, f"reasoning effort {summary['effort']!r}, not {self.effort}"
        if summary["calls"].count(("Read", request)) != 1:
            return name, "the request was not read exactly once"
        return name, ""

    def _call(self, role: str, system: str, user: str, payload: dict | None) -> tuple[str, int, int, float]:
        key = hashlib.sha256(json.dumps([self.name, system, user], ensure_ascii=False).encode()).hexdigest()[:20]
        request, answer = self.queue / f"{key}.request.md", self.queue / f"{key}.answer.txt"
        if not answer.is_file():
            temporary = request.with_suffix(f".{threading.get_ident()}.tmp")
            temporary.write_text("=== SYSTEM PROMPT ===\n" + system + "\n\n=== USER MESSAGE ===\n" + user + "\n",
                                 encoding="utf-8")
            os.replace(temporary, request)
            (self.queue / f"{key}.meta.json").write_text(json.dumps(
                {"role": role, "queued": time.time(), "chars": len(system) + len(user)}), encoding="utf-8")
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if (self.queue / "STOP").is_file():
                raise NetworkDown(f"{role}: the queue was stopped (file STOP in {self.queue})")
            try:
                # A worker can fail without producing an answer. Respect the queue's failure marker.
                failed = self.queue / f"{key}.failed"
                if failed.is_file():
                    reason = failed.read_text(encoding="utf-8").strip()[:300]
                    with open(self.queue / "rejected.log", "a", encoding="utf-8") as log:
                        log.write(json.dumps({"time": time.strftime("%F %T"), "key": key, "role": role,
                                              "record": "", "problem": reason}, ensure_ascii=False) + "\n")
                    for suffix in ("request.md", "sent", "failed"):
                        (self.queue / f"{key}.{suffix}").unlink(missing_ok=True)
                    raise LLMError(f"{role}: no usable answer for request {key} ({reason})")
                if answer.is_file() and time.time() - answer.stat().st_mtime > 1.5:      # not while being written
                    text = answer.read_text(encoding="utf-8").strip()
                    if text and self.records is None:
                        return text, 0, 0, 0.0
                    if text:
                        rejected_file = self.queue / f"{key}.rejected"
                        rejected = rejected_file.read_text(encoding="utf-8").split() if rejected_file.is_file() else []
                        name, problem = self._check(key, set(rejected))
                        if not problem:
                            return text, 0, 0, 0.0
                        # Not usable: remove the answer and let the request be handed out once more.
                        rejected.append(name or f"none-{len(rejected)}")
                        rejected_file.write_text("\n".join(rejected), encoding="utf-8")
                        with open(self.queue / "rejected.log", "a", encoding="utf-8") as log:
                            log.write(json.dumps({"time": time.strftime("%F %T"), "key": key, "role": role,
                                                  "record": name, "problem": problem}, ensure_ascii=False) + "\n")
                        answer.unlink(missing_ok=True)
                        (self.queue / f"{key}.sent").unlink(missing_ok=True)
                        if len(rejected) >= 2:
                            request.unlink(missing_ok=True)
                            raise LLMError(f"{role}: no usable answer for request {key} after {len(rejected)} tries ({problem})")
            except OSError:
                pass
            time.sleep(1.0)
        raise NetworkDown(f"{role}: no answer file within {self.timeout:.0f}s for request {key}")


def cooccurrence_handler(role: str, payload: dict | None) -> dict:
    """Offline stand-in for a model: a pair is related when both entities share a sentence.

    Useful only for checking that the plumbing runs end to end without API calls."""
    payload = payload or {}
    if role == "extractor":
        relations = []
        for pair in payload.get("pairs", []):
            shared = sorted(set(pair["head_sids"]) & set(pair["tail_sids"]))
            if shared:
                relations.append({"pair": pair["pid"], "predicate": pair["options"][0],
                                  "evidence": [f"S{shared[0]}"], "reason": "co-occurrence"})
        return {"relations": relations}
    if role == "extractor_revise":
        return {"decisions": [{"pair": item["pid"], "action": "withdraw"} for item in payload.get("rejected", [])]}
    if role == "verifier":
        return {"verdicts": [{"pair": item["pid"], "predicate": item["predicate"], "verdict": "accept"}
                             for item in payload.get("proposals", [])]}
    if role == "resolver":
        return {"entities": [], "corrections": [], "additions": []}
    return {"rules": []}


class MockLLM(BaseLLM):
    """Answers from a Python function instead of an API. No cache unless one is passed."""

    name = "mock"

    def __init__(self, handler: Callable[[str, dict | None], dict] = cooccurrence_handler, **kwargs):
        super().__init__(**kwargs)
        self.handler = handler

    def _call(self, role: str, system: str, user: str, payload: dict | None) -> tuple[str, int, int, float]:
        return json.dumps(self.handler(role, payload)), 0, 0, 0.0
