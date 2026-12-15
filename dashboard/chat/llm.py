"""The chat's models: streamed OpenAI-compatible chat completions, tried in a
ranked order, with one memory of which models are down shared by every viewer.

The gateway behind the chat serves several models of very different quality
and speed, any of which can be retired, overloaded or simply unreachable for a
while. :class:`ModelRouter` asks the best one that is up; a model that fails
before finishing is marked down for a cooldown — for every session of the
process, so only one viewer ever waits on a dead backend — and the same request
moves to the next. A cooled-down model is tried again once its cooldown ends,
and the cooldown doubles while it keeps failing.

Only a model's own unavailability is remembered. A failure that belongs to the
request — the gateway rejecting this conversation (HTTP 400/413/422, e.g. too
long for that model's context) or the reply running into the output limit —
moves the request to the next model and leaves every other viewer's choice of
model alone. A rate limit cools a model down briefly; anything else (no
connection, an error status, a stream that stops before the reply finished)
marks it down.

Every call streams: the gateway answers long non-streamed calls with a proxy
timeout, and the viewer should see the answer as it is written. A model that
sends nothing for :data:`READ_TIMEOUT` seconds counts as down. A reply counts
only once the stream says it finished.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import queue
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TypeVar

import requests

_log = logging.getLogger(__name__)

CONNECT_TIMEOUT = 10
#: Seconds without a byte from the model before it counts as down.
READ_TIMEOUT = 30
#: Cooldown after a model's first failure; doubled per further failure in a row.
BASE_COOLDOWN = 300.0
MAX_COOLDOWN = 3600.0
#: Pause after a rate limit, which says the model is up but busy.
BUSY_COOLDOWN = 60.0
#: How long the gateway's model listing is trusted.
LISTING_TTL = 600.0
MAX_TOKENS = 8192
#: Lines read after ``[DONE]`` to reuse the connection (see :func:`_drain`).
DRAIN_LINES = 8
#: Sessions kept for the next call; more are closed once their call is over.
MAX_IDLE_SESSIONS = 8
#: Seconds :func:`in_background` waits for an event before calling its *wait*.
POLL_INTERVAL = 0.1

_T = TypeVar("_T")


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ModelSelected:
    """A model starts on the request."""

    model: str


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ModelFailed:
    """*model* failed; anything it streamed is void, and the next model starts over."""

    model: str
    reason: str


@dataclass(frozen=True)
class Completed:
    model: str
    content: str
    tool_calls: tuple[ToolCall, ...]
    finish_reason: str | None


class NoModelAvailable(RuntimeError):
    """Every configured model failed this request. *rejected* when each one
    rejected the request itself rather than being unavailable."""

    def __init__(self, reason: str, *, rejected: bool = False):
        super().__init__(reason)
        self.rejected = rejected


#: How a call failed, which decides what the shared health remembers.
DOWN, BUSY, REJECTED = "down", "busy", "rejected"
#: Statuses that judge the request rather than the model.
_REQUEST_STATUSES = frozenset({400, 413, 422})


class _Cancelled(Exception):
    """The caller stopped wanting the reply."""


class _CallFailed(Exception):
    def __init__(self, reason: str, *, kind: str = DOWN):
        super().__init__(reason)
        self.kind = kind


@dataclass
class _Health:
    failures: int = 0
    down_until: float = 0.0


@dataclass
class ModelRouter:
    url: str
    api_key: str = field(repr=False)
    models: tuple[str, ...]
    #: A session for every call, for tests; by default each call borrows one
    #: of its own (see :meth:`_session`).
    session: requests.Session | None = None
    clock: Callable[[], float] = time.monotonic
    _health: dict[str, _Health] = field(init=False, repr=False)
    _listed: frozenset[str] | None = field(default=None, init=False, repr=False)
    _listed_at: float = field(default=-math.inf, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _idle: list[requests.Session] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.models:
            raise ValueError("ModelRouter needs at least one model")
        self._health = {m: _Health() for m in self.models}

    # ── which models to try ──────────────────────────────────────────────────

    def ranked(self) -> list[str]:
        """The models to try, best first: those the gateway lists and that are
        not cooling down. When every one is cooling down, the one recovering
        soonest, so a request is never refused without a try."""
        listed = self._listing()
        now = self.clock()
        with self._lock:
            usable = [m for m in self.models if listed is None or m in listed]
            if not usable:
                usable = list(self.models)
            up = [m for m in usable if self._health[m].down_until <= now]
            return up or sorted(usable, key=lambda m: self._health[m].down_until)[:1]

    def status(self) -> dict[str, str]:
        """Each model's state, for the drawer's footer: ``up``, ``unlisted`` or
        ``down for N min``."""
        listed = self._listed
        now = self.clock()
        out = {}
        with self._lock:
            for m in self.models:
                h = self._health[m]
                if listed is not None and m not in listed:
                    out[m] = "unlisted"
                elif h.down_until > now:
                    out[m] = f"down for {math.ceil((h.down_until - now) / 60)} min"
                else:
                    out[m] = "up"
        return out

    def _listing(self) -> frozenset[str] | None:
        """The gateway's model ids, re-read every :data:`LISTING_TTL` seconds;
        ``None`` (filter nothing) until a listing has answered."""
        now = self.clock()
        with self._lock:
            if now - self._listed_at < LISTING_TTL:
                return self._listed
            self._listed_at = now
        try:
            with self._session() as session:
                resp = session.get(
                    f"{self.url}/models", timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
                    headers={"Authorization": f"Bearer {self.api_key}"},
                )
                resp.raise_for_status()
                listed = frozenset(m["id"] for m in resp.json().get("data", []) if "id" in m)
        except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
            _log.warning("chat: model listing failed — %s", exc)
            return self._listed
        with self._lock:
            self._listed = listed or None
        return self._listed

    @contextmanager
    def _session(self) -> Iterator[requests.Session]:
        """A session for one call: an idle one, else a new one, given back once
        the call is over. One router serves every viewer, and each completion
        is read on a thread of its own (:func:`in_background`), so sessions
        are shared by calls, not threads: a session is not thread-safe, and a
        new one per call would open a new connection to the gateway for every
        round of a question."""
        if self.session is not None:
            yield self.session
            return
        with self._lock:
            session = self._idle.pop() if self._idle else requests.Session()
        try:
            yield session
        finally:
            with self._lock:
                if len(self._idle) < MAX_IDLE_SESSIONS:
                    self._idle.append(session)
                    session = None
            if session is not None:
                session.close()

    def _failed(self, model: str, exc: _CallFailed) -> None:
        if exc.kind == REJECTED:
            _log.info("chat: %s rejected the request (%s)", model, exc)
            return
        with self._lock:
            h = self._health[model]
            if exc.kind == BUSY:
                # A rate limit says the model is up: a flat pause, no strike.
                cooldown = BUSY_COOLDOWN
            else:
                h.failures += 1
                cooldown = min(BASE_COOLDOWN * 2 ** min(h.failures - 1, 6), MAX_COOLDOWN)
            h.down_until = self.clock() + cooldown
        _log.warning("chat: %s failed (%s); skipped for %.0f s", model, exc, cooldown)

    def _succeeded(self, model: str) -> None:
        with self._lock:
            self._health[model] = _Health()

    # ── one request ─────────────────────────────────────────────────────────

    def complete(
        self, messages: list[dict], tools: list[dict] | None = None, *,
        tool_choice: str = "auto", cancelled: threading.Event | None = None,
    ) -> Iterator[ModelSelected | TextDelta | ModelFailed | Completed]:
        """Stream one completion from the best model that answers, ending with
        :class:`Completed`. Raises :class:`NoModelAvailable` when none did.

        Once *cancelled* is set the completion ends, with no :class:`Completed`,
        as soon as the stream sends anything, a heartbeat included, or falls
        silent for :data:`READ_TIMEOUT`; how it ends is no judgment on the
        model, which another viewer may be waiting for."""
        last: _CallFailed | None = None
        kinds: set[str] = set()
        for model in self.ranked():
            if cancelled is not None and cancelled.is_set():
                return
            yield ModelSelected(model)
            text: list[str] = []
            calls: dict[int, dict] = {}
            finish = None
            try:
                for kind, payload in self._stream(model, messages, tools, tool_choice, cancelled):
                    if kind == "text":
                        text.append(payload)
                        yield TextDelta(payload)
                    elif kind == "tool":
                        slot = calls.setdefault(payload.get("index", 0), {"id": "", "name": "", "args": ""})
                        slot["id"] = payload.get("id") or slot["id"]
                        fn = payload.get("function") or {}
                        slot["name"] += fn.get("name") or ""
                        slot["args"] += fn.get("arguments") or ""
                    elif kind == "finish":
                        finish = payload
                if finish == "length":
                    raise _CallFailed("reply cut at the output limit", kind=REJECTED)
                if not text and not calls:
                    raise _CallFailed("empty reply")
                if any(not c["name"] for c in calls.values()):
                    raise _CallFailed("tool call without a name")
            except _Cancelled:
                return
            except _CallFailed as exc:
                if cancelled is not None and cancelled.is_set():
                    return
                self._failed(model, exc)
                last = exc
                kinds.add(exc.kind)
                yield ModelFailed(model, str(exc))
                continue
            self._succeeded(model)
            yield Completed(
                model, "".join(text),
                tuple(
                    ToolCall(c["id"] or f"call_{i}", c["name"], c["args"] or "{}")
                    for i, c in sorted(calls.items())
                ),
                finish,
            )
            return
        raise NoModelAvailable(
            str(last) if last else "no model is configured", rejected=kinds == {REJECTED},
        )

    def _stream(
        self, model: str, messages: list[dict], tools: list[dict] | None, tool_choice: str,
        cancelled: threading.Event | None = None,
    ) -> Iterator[tuple[str, object]]:
        with self._session() as session:
            yield from self._stream_on(session, model, messages, tools, tool_choice, cancelled)

    def _stream_on(
        self, session: requests.Session, model: str, messages: list[dict],
        tools: list[dict] | None, tool_choice: str, cancelled: threading.Event | None,
    ) -> Iterator[tuple[str, object]]:
        body: dict = {"model": model, "messages": messages, "max_tokens": MAX_TOKENS, "stream": True}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice
        try:
            resp = session.post(
                f"{self.url}/chat/completions", json=body, stream=True,
                timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
        except requests.RequestException as exc:
            raise _CallFailed(f"{type(exc).__name__}: {exc}") from exc
        with resp:
            if resp.status_code != 200:
                # A prefix only: a proxy's error page can be large. The status
                # decides, whether or not its body can still be read.
                try:
                    body = next(resp.iter_content(1024), b"").decode("utf-8", errors="replace")
                except requests.RequestException as exc:
                    body = f"(body unreadable: {type(exc).__name__})"
                raise _CallFailed(
                    f"HTTP {resp.status_code}: {body[:200]}", kind=_kind(resp.status_code),
                )
            finished = False
            try:
                lines = resp.iter_lines(decode_unicode=True)
                for line in lines:
                    # Every line, heartbeats and reasoning too: a cancelled
                    # stream that only ever sends those must still end.
                    if cancelled is not None and cancelled.is_set():
                        raise _Cancelled
                    if not line:
                        continue
                    data = line[5:].strip() if line.startswith("data:") else line.strip()
                    if data == "[DONE]":
                        finished = True
                        break
                    try:
                        chunk = json.loads(data)
                    except ValueError:
                        continue
                    if chunk.get("error"):
                        raise _CallFailed(str(chunk["error"])[:300], kind=_error_kind(chunk["error"]))
                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") or {}
                        if delta.get("content"):
                            yield "text", delta["content"]
                        for tc in delta.get("tool_calls") or []:
                            yield "tool", tc
                        if choice.get("finish_reason"):
                            finished = True
                            yield "finish", choice["finish_reason"]
            except requests.RequestException as exc:
                raise _CallFailed(f"{type(exc).__name__}: {exc}") from exc
            if not finished:
                raise _CallFailed("the stream ended before the reply finished")
            _drain(lines)


def _kind(status: int | None) -> str:
    """How an HTTP status judges a call (see the module docstring)."""
    if status in _REQUEST_STATUSES:
        return REJECTED
    return BUSY if status == 429 else DOWN


def _error_kind(error: object) -> str:
    """How an error sent inside the stream judges the call: by its status code
    when it carries one, else by its OpenAI-style type, as an HTTP error would."""
    if isinstance(error, dict):
        try:
            return _kind(int(error.get("code")))
        except (TypeError, ValueError):
            pass
        kind = str(error.get("type") or "")
        if kind in ("invalid_request_error", "context_length_exceeded"):
            return REJECTED
        if kind in ("rate_limit_error", "rate_limit_exceeded"):
            return BUSY
    return DOWN


def _drain(lines: Iterator[str]) -> None:
    """Read what a finished stream still holds after ``[DONE]`` (its last,
    empty chunk) through the iterator that read the rest, so the stream ends
    cleanly and its connection goes back to the session's pool for the next
    call. Abandoned unfinished, the iterator closes the connection once it is
    collected, even after the pool has it back. A stream sending more than
    :data:`DRAIN_LINES` lines after ``[DONE]`` is closed instead."""
    try:
        for _ in itertools.islice(lines, DRAIN_LINES):
            pass
    except requests.RequestException:
        pass


def in_background(
    events: Iterator[_T], wait: Callable[[], None], poll: float = POLL_INTERVAL,
    stop: threading.Event | None = None,
) -> Iterator[_T]:
    """*events*, produced on a thread of their own, with *wait* called whenever
    none has arrived for *poll* seconds.

    A model can think for many seconds before its first word, and whatever
    reads its stream blocks all that time. Here a thread of its own blocks, and
    the caller's thread keeps calling *wait*: for the chat window, a point where
    Streamlit can stop the answer. Closing this iterator, as a stop does, sets
    *stop*, and the producer then ends at its next event; pass the same event
    to :meth:`ModelRouter.complete` as *cancelled*, and the model's stream ends
    at its next line, or once the model has been silent for
    :data:`READ_TIMEOUT` seconds, without counting against the model.
    """
    channel: queue.SimpleQueue = queue.SimpleQueue()
    stop = stop if stop is not None else threading.Event()

    def produce() -> None:
        try:
            for event in events:
                if stop.is_set():
                    break
                channel.put(("event", event))
        except BaseException as exc:  # noqa: BLE001 - handed to the caller's thread
            channel.put(("error", exc))
        else:
            channel.put(("end", None))
        finally:
            close = getattr(events, "close", None)
            if close is not None:
                close()

    threading.Thread(target=produce, name="k4b-chat-stream", daemon=True).start()
    try:
        while True:
            try:
                kind, item = channel.get(timeout=poll)
            except queue.Empty:
                wait()
                continue
            if kind == "end":
                return
            if kind == "error":
                raise item
            yield item
    finally:
        stop.set()
