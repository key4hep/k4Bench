"""One question, start to finish: the model and the tools taking turns.

:func:`run_turn` streams events for the window to draw — which model is
writing, the text as it arrives, each tool as it starts and ends — and ends
with :class:`TurnFinished`, which carries the messages to keep for the next
question.

A question has a budget: at most :data:`MAX_STEPS` rounds of tool calls, at
most :data:`MAX_TOOL_CALLS` calls and :data:`MAX_TOOL_CHARS` characters of
tool results. Once it is spent, the tools say so instead of running and the
next round must answer with what it has. That bounds both the work one
question can make the dashboard do and how long a conversation the models are
sent.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass

from chat.llm import Completed, ModelFailed, ModelRouter, ModelSelected, TextDelta
from chat.tools import Toolbox

MAX_STEPS = 8
MAX_TOOL_CALLS = 12
MAX_TOOL_CHARS = 80_000
#: Questions kept for follow-ups; older ones are dropped.
KEEP_TURNS = 6
#: Of the kept questions, the tool results of all but the newest this many are
#: shortened: the answers built on them stay, the raw data can be read again.
FULL_TOOL_TURNS = 2
#: The most characters of earlier conversation kept; the oldest questions go first.
MAX_HISTORY_CHARS = 60_000

_SPENT = json.dumps({"error": "This question's lookup budget is spent: answer with what you have."})
#: Asked of the last round, which has no tools left: an answer from what was
#: found, partial if need be, rather than nothing.
_ANSWER_NOW = (
    "No lookups are left for this question. Answer it now from the tool results above. "
    "If they settle only part of it, give that part with its evidence and say what is "
    "missing and how the question could be narrowed."
)
_NO_ANSWER = (
    "I ran out of lookups before I could answer this. Please try a narrower question, "
    "e.g. naming the suite, detector, sample or night."
)
_NO_REPLY = "I could not find an answer in the data."
_DROPPED = "(earlier tool result dropped; call the tool again if needed)"
_SHORTENED = " …[shortened]"


@dataclass(frozen=True)
class ToolStarted:
    call_id: str
    name: str
    label: str


@dataclass(frozen=True)
class ToolFinished:
    call_id: str
    name: str
    label: str
    ok: bool


@dataclass(frozen=True)
class TurnFinished:
    answer: str
    model: str
    #: This question's messages — question, tool calls and results, answer —
    #: to append to the conversation.
    messages: list[dict]


Event = ModelSelected | TextDelta | ModelFailed | ToolStarted | ToolFinished | TurnFinished


def run_turn(
    router: ModelRouter, toolbox: Toolbox, system: str, history: list[dict], question: str,
    *, cancelled: threading.Event | None = None,
) -> Iterator[Event]:
    """Answer *question* given the earlier *history* (see the module docstring).
    Raises :class:`chat.llm.NoModelAvailable` when no model answers.

    Once *cancelled* is set, the model's stream ends at its next line (see
    :meth:`chat.llm.ModelRouter.complete`) and no further lookup runs: the
    turn ends without :class:`TurnFinished`."""
    turn: list[dict] = [{"role": "user", "content": question}]
    calls_made, chars_read = 0, 0
    spent = False
    for step in range(MAX_STEPS + 1):
        final = spent or step == MAX_STEPS
        messages = [{"role": "system", "content": system}, *history, *turn]
        if final:
            messages.append({"role": "user", "content": _ANSWER_NOW})
        completed: Completed | None = None
        # The last round is offered no tools at all: a model told only
        # tool_choice "none" may still call one, and then leave no answer.
        # Closed however this turn ends, so a stopped turn stops its stream
        # at once rather than whenever the garbage collector gets to it.
        with closing(router.complete(
            messages, None if final else toolbox.schemas, cancelled=cancelled,
        )) as events:
            for event in events:
                if isinstance(event, Completed):
                    completed = event
                else:
                    yield event
        if completed is None:
            # Only a cancelled completion ends without a reply.
            assert cancelled is not None and cancelled.is_set()
            return
        if not completed.tool_calls or final:
            answer = completed.content.strip() or (_NO_ANSWER if final else _NO_REPLY)
            turn.append({"role": "assistant", "content": answer})
            yield TurnFinished(answer, completed.model, turn)
            return
        ids = [c.id or f"call_{step}_{i}" for i, c in enumerate(completed.tool_calls)]
        turn.append({
            "role": "assistant", "content": completed.content or None,
            "tool_calls": [
                {"id": call_id, "type": "function",
                 "function": {"name": c.name, "arguments": _as_object(c.arguments)}}
                for call_id, c in zip(ids, completed.tool_calls)
            ],
        })
        for call_id, call in zip(ids, completed.tool_calls):
            label = toolbox.label(call.name, _args(call.arguments))
            if spent:
                turn.append({"role": "tool", "tool_call_id": call_id, "content": _SPENT})
                continue
            yield ToolStarted(call_id, call.name, label)
            # Checked after the yield, during which the viewer can stop: a
            # lookup can download many runs.
            if cancelled is not None and cancelled.is_set():
                return
            result, ok = toolbox.run(call.name, call.arguments)
            result = _clip(result, MAX_TOOL_CHARS - chars_read)
            calls_made += 1
            chars_read += len(result)
            # Spent as soon as it is reached: the next round must answer.
            spent = calls_made >= MAX_TOOL_CALLS or chars_read >= MAX_TOOL_CHARS
            yield ToolFinished(call_id, call.name, label, ok)
            turn.append({"role": "tool", "tool_call_id": call_id, "content": result})


def compact_history(history: list[dict]) -> list[dict]:
    """*history* trimmed for the next question and for keeping: the last
    :data:`KEEP_TURNS` questions, older tool results shortened
    (:data:`FULL_TOOL_TURNS`), and whole questions dropped, oldest first, until
    it fits :data:`MAX_HISTORY_CHARS`."""
    starts = [i for i, m in enumerate(history) if m["role"] == "user"]
    kept = history[starts[-KEEP_TURNS]:] if len(starts) > KEEP_TURNS else list(history)
    starts = [i for i, m in enumerate(kept) if m["role"] == "user"]
    cutoff = starts[-FULL_TOOL_TURNS] if len(starts) > FULL_TOOL_TURNS else 0
    kept = [
        {**m, "content": _DROPPED} if i < cutoff and m["role"] == "tool" else m
        for i, m in enumerate(kept)
    ]
    while _size(kept) > MAX_HISTORY_CHARS:
        starts = [i for i, m in enumerate(kept) if m["role"] == "user"]
        if len(starts) < 2:
            break
        kept = kept[starts[1]:]
    # One question too large on its own keeps its question and answers, and
    # loses its tool results, largest first, until it fits.
    for i in sorted((i for i, m in enumerate(kept) if m["role"] == "tool"),
                    key=lambda i: -len(kept[i]["content"])):
        if _size(kept) <= MAX_HISTORY_CHARS:
            break
        kept[i] = {**kept[i], "content": _DROPPED}
    # Its assistant messages alone can still be too long: shorten them too.
    for i in sorted((i for i, m in enumerate(kept)
                     if m["role"] == "assistant" and isinstance(m.get("content"), str)),
                    key=lambda i: -len(kept[i]["content"])):
        if _size(kept) <= MAX_HISTORY_CHARS:
            break
        excess = _size(kept) - MAX_HISTORY_CHARS
        text = kept[i]["content"]
        keep = max(0, len(text) - excess - len(_SHORTENED))
        kept[i] = {**kept[i], "content": text[:keep] + _SHORTENED}
    return kept


def _clip(result: str, allowance: int) -> str:
    """*result* within the question's remaining *allowance* of characters."""
    if len(result) <= allowance:
        return result
    note = " …[cut: this question's lookup budget is spent]"
    if allowance <= len(note):
        return note[:max(0, allowance)]
    return result[: allowance - len(note)] + note


def _size(messages: list[dict]) -> int:
    return sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)


def _args(arguments: str) -> dict:
    try:
        parsed = json.loads(arguments or "{}")
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _as_object(arguments: str) -> str:
    """*arguments* if they are a JSON object, else ``{}``: the conversation is
    sent back with every request, and a gateway may reject a malformed call in
    it. The tool's result already tells the model what was wrong."""
    try:
        return arguments if isinstance(json.loads(arguments or ""), dict) else "{}"
    except ValueError:
        return "{}"
