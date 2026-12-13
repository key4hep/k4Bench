"""One question, start to finish: the model and the tools taking turns.

:func:`run_turn` streams events for the drawer to draw — which model is
writing, the text as it arrives, each tool as it starts and ends — and ends
with :class:`TurnFinished`, which carries the messages to keep for the next
question. The model may call tools for :data:`MAX_STEPS` rounds; the round
after that must answer with what it has.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass

from chat.llm import Completed, ModelFailed, ModelRouter, ModelSelected, TextDelta
from chat.tools import Toolbox

MAX_STEPS = 8
#: Questions kept for follow-ups; older ones are dropped.
KEEP_TURNS = 6
#: Of the kept questions, the tool results of all but the newest this many are
#: shortened: the answers built on them stay, the raw data can be read again.
FULL_TOOL_TURNS = 2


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
) -> Iterator[Event]:
    """Answer *question* given the earlier *history* (see the module docstring).
    Raises :class:`chat.llm.NoModelAvailable` when no model answers."""
    turn: list[dict] = [{"role": "user", "content": question}]
    for step in range(MAX_STEPS + 1):
        final = step == MAX_STEPS
        messages = [{"role": "system", "content": system}, *history, *turn]
        completed: Completed | None = None
        for event in router.complete(
            messages, toolbox.schemas, tool_choice="none" if final else "auto",
        ):
            if isinstance(event, Completed):
                completed = event
            else:
                yield event
        assert completed is not None
        if not completed.tool_calls or final:
            answer = completed.content.strip() or "I could not find an answer in the data."
            turn.append({"role": "assistant", "content": answer})
            yield TurnFinished(answer, completed.model, turn)
            return
        turn.append({
            "role": "assistant", "content": completed.content or None,
            "tool_calls": [
                {"id": c.id or f"call_{step}_{i}", "type": "function",
                 "function": {"name": c.name, "arguments": c.arguments}}
                for i, c in enumerate(completed.tool_calls)
            ],
        })
        for i, call in enumerate(completed.tool_calls):
            call_id = call.id or f"call_{step}_{i}"
            label = toolbox.label(call.name, _args(call.arguments))
            yield ToolStarted(call_id, call.name, label)
            result, ok = toolbox.run(call.name, call.arguments)
            yield ToolFinished(call_id, call.name, label, ok)
            turn.append({"role": "tool", "tool_call_id": call_id, "content": result})


def compact_history(history: list[dict]) -> list[dict]:
    """*history* trimmed for the next question (see :data:`KEEP_TURNS`)."""
    starts = [i for i, m in enumerate(history) if m["role"] == "user"]
    kept = history[starts[-KEEP_TURNS]:] if len(starts) > KEEP_TURNS else list(history)
    starts = [i for i, m in enumerate(kept) if m["role"] == "user"]
    cutoff = starts[-FULL_TOOL_TURNS] if len(starts) > FULL_TOOL_TURNS else 0
    return [
        {**m, "content": "(earlier tool result dropped; call the tool again if needed)"}
        if i < cutoff and m["role"] == "tool" else m
        for i, m in enumerate(kept)
    ]


def _args(arguments: str) -> dict:
    try:
        parsed = json.loads(arguments or "{}")
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}
