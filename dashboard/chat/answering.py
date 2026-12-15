"""One question answered on a thread of its own, for the chat window to show as
it goes.

The window's runs must stay short: a click in the window, its Stop button
included, waits for the run it lands in to end. So the window does not answer
a question itself. It starts an :class:`Answer`, which runs the turn on a thread
of its own, and draws how far the answer has got a few times a second until it
is over. A stop takes effect at once: the answer is over as far as it got, and
its thread, told to stop, ends at the model's next line or the next lookup.
Nothing the page does stops an answer, so it survives the viewer using the page
meanwhile.

Nothing here calls Streamlit: an answer reads the store through the dashboard's
caches, which work from any thread.
"""

from __future__ import annotations

import logging
import threading
from contextlib import closing
from dataclasses import dataclass, field

from chat.agent import ToolFinished, ToolStarted, TurnFinished, run_turn
from chat.llm import ModelFailed, ModelRouter, ModelSelected, NoModelAvailable, TextDelta
from chat.prompt import with_view
from chat.tools import Toolbox

_log = logging.getLogger(__name__)

#: What the model is told of an answer the viewer stopped.
STOPPED_NOTE = "[The viewer stopped this answer here.]"
#: Shown for an answer stopped before its first word.
STOPPED_EMPTY = "*Stopped before any answer was written.*"
_FAILED = "Something went wrong while answering. Please try again."


@dataclass(frozen=True)
class Progress:
    """How far an answer has got: its record for the window
    (``{"role", "content", "model", "lookups", "notes"}``), the lookup running
    now, and whether it is over."""

    record: dict
    working: str | None
    done: bool


@dataclass
class Answer:
    """*question*, asked from *view* (:meth:`chat.view.DashboardView.as_dict`),
    answered on a thread of its own (see the module docstring)."""

    question: str
    view: dict | None = None
    _record: dict = field(default_factory=lambda: {
        "role": "assistant", "content": "", "model": None, "lookups": [], "notes": [],
    })
    _messages: list[dict] = field(default_factory=list)
    _working: str | None = None
    _done: bool = False
    _taken: bool = False
    _cancelled: threading.Event = field(default_factory=threading.Event)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def start(
        self, router: ModelRouter, toolbox: Toolbox, system: str, history: list[dict],
    ) -> Answer:
        """Answer the question given the earlier *history*, on a thread of its
        own; *toolbox* is closed once it is over. An answer whose thread
        cannot start is over at once, saying so."""
        thread = threading.Thread(
            target=self._run, args=(router, toolbox, system, history),
            name="k4b-chat-answer", daemon=True,
        )
        try:
            thread.start()
        except RuntimeError:  # the process is out of threads
            _log.exception("chat: could not start an answer")
            self._fail(_FAILED)
            toolbox.close()
        return self

    def progress(self) -> Progress:
        with self._lock:
            return Progress(
                {**self._record, "lookups": list(self._record["lookups"]),
                 "notes": list(self._record["notes"])},
                self._working, self._done,
            )

    def stop(self) -> None:
        """Make it over as far as it got, marked as stopped, and tell its
        thread to stop."""
        with self._lock:
            if self._done:
                return
            self._done = True
            self._cancelled.set()
            partial = self._record["content"].strip()
            self._record = {
                **self._record, "content": partial or STOPPED_EMPTY, "model": None,
                "notes": [*self._record["notes"], "Stopped"] if partial else self._record["notes"],
            }
            self._messages = [
                {"role": "user", "content": with_view(self.question, self.view)},
                {"role": "assistant",
                 "content": f"{partial}\n\n{STOPPED_NOTE}" if partial else STOPPED_NOTE},
            ]

    def take(self) -> tuple[dict, list[dict]] | None:
        """Once it is over, and only once: its record for the window and its
        messages to add to the conversation the model is sent."""
        with self._lock:
            if not self._done or self._taken:
                return None
            self._taken = True
            return self._record, self._messages

    def _run(
        self, router: ModelRouter, toolbox: Toolbox, system: str, history: list[dict],
    ) -> None:
        try:
            with closing(run_turn(
                router, toolbox, system, history, with_view(self.question, self.view),
                cancelled=self._cancelled,
            )) as turn:
                for event in turn:
                    with self._lock:
                        if self._done:
                            return
                        self._apply(event)
        except NoModelAvailable as exc:
            _log.error("chat: no model answered — %s", exc)
            self._fail(
                "This conversation could not be answered, probably because it has grown "
                "too long. Start a new chat and ask again." if exc.rejected else
                "The AI models are not reachable right now. Please try again in a few minutes.",
                note="No model answered.",
            )
        except Exception:  # noqa: BLE001 - the window must survive anything a turn throws
            _log.exception("chat: turn failed")
            self._fail(_FAILED)
        finally:
            # Over before the cleanup, which must not hold it up or undo it.
            with self._lock:
                self._done = True
            try:
                toolbox.close()
            except Exception:  # noqa: BLE001 - the answer stands without it
                _log.exception("chat: closing an answer's tables failed")

    def _apply(self, event) -> None:
        """Take in one event of the turn, under the lock. The last one makes
        the answer over in the same step, so a late stop finds it finished."""
        record = self._record
        if isinstance(event, ModelSelected):
            record["content"] = ""
        elif isinstance(event, TextDelta):
            record["content"] += event.text
        elif isinstance(event, ModelFailed):
            record["notes"].append(f"{event.model} did not answer; switched to the next model.")
            _log.warning("chat: %s failed — %s", event.model, event.reason)
        elif isinstance(event, ToolStarted):
            self._working = event.label
        elif isinstance(event, ToolFinished):
            icon = ":material/check:" if event.ok else ":material/close:"
            record["lookups"].append((icon, event.label))
            self._working = None
        elif isinstance(event, TurnFinished):
            record["content"] = event.answer
            record["model"] = event.model
            self._messages = event.messages
            self._working = None
            self._done = True

    def _fail(self, content: str, note: str | None = None) -> None:
        """Make it over, saying why there is no answer."""
        with self._lock:
            if self._done:
                return
            self._record["content"] = content
            if note:
                self._record["notes"].append(note)
            self._working = None
            self._done = True
