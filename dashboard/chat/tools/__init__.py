"""The chat's tools: read-only questions to the run store.

Three kinds, because three kinds of question come up:

* **Curated** tools answer the common questions from the parsed nightly
  reports (:mod:`.nightly`), the blame sidecars (:mod:`.blame`) and the stack
  provenance (:mod:`.stacks`), compactly and with the dashboard's own deep
  links — what a night flagged, why, what changed in the stack. They read
  through the dashboard's caches, so a night the viewer has open costs nothing
  more.
* **SQL** tools (:mod:`.sql`) load store data as tables and query them, for
  questions that need many values at once: the slowest, the most, averages,
  trends, comparisons.
* **Store** tools (:mod:`.files`) reach everything else on the store: list any
  directory, read any file — a slice of a JSON document, a grep of a log, the
  head of a CSV. Bounded in size, never executing anything.

Every tool returns a JSON-serialisable dict; :meth:`Toolbox.run` turns it into
the text the model reads, and turns a failure into an error the model can act
on rather than an exception.
"""

from __future__ import annotations

import json

from chat.query import QueryError
from chat.tools import blame, files, nightly, sql, stacks
from chat.tools.base import MAX_RESULT_CHARS, Context, StoreAccess, Tool, ToolError, obj

__all__ = ["MAX_RESULT_CHARS", "TOOLS", "StoreAccess", "Tool", "ToolError", "Toolbox"]


def get_current_view(ctx: Context) -> dict:
    view = ctx.view()
    if not view:
        return {"view": None, "note": "The viewer has no dashboard page open yet."}
    return {"view": view}


CURRENT_VIEW = Tool(
    "get_current_view",
    "What the viewer currently has open on the dashboard: page, section, detector, "
    "platform, sample, release, run, trend window and URL parameters. Call it when the "
    "question refers to 'this', 'here' or what they are looking at.",
    obj({}), lambda a: "Looking at your current view",
    get_current_view,
)

#: Every tool, in the order the model is offered them.
TOOLS: tuple[Tool, ...] = (
    CURRENT_VIEW,
    nightly.LIST_REPORT_NIGHTS,
    nightly.NIGHT_SUMMARY,
    nightly.REGRESSIONS,
    blame.BLAME,
    nightly.METRIC_HISTORY,
    sql.LOAD_TABLE,
    sql.SQL,
    stacks.STACK_CHANGES,
    files.BROWSE_STORE,
    files.READ_STORE_FILE,
)

_BY_NAME = {t.name: t for t in TOOLS}


class Toolbox(Context):
    """The tools of one question, and what they share (:class:`Context`)."""

    @property
    def schemas(self) -> list[dict]:
        return [t.schema() for t in TOOLS]

    def label(self, name: str, args: dict) -> str:
        tool = _BY_NAME.get(name)
        try:
            return tool.label(args) if tool else f"Calling {name}"
        except Exception:  # noqa: BLE001 - a label must never break a turn
            return f"Calling {name}"

    def run(self, name: str, arguments: str | dict) -> tuple[str, bool]:
        """The tool's result as text for the model, and whether it succeeded."""
        try:
            args = json.loads(arguments or "{}") if isinstance(arguments, str) else dict(arguments)
            if not isinstance(args, dict):
                raise ToolError("arguments must be a JSON object")
            if name not in _BY_NAME:
                raise ToolError(f"unknown tool {name!r}")
            result = _BY_NAME[name].run(self, **args)
            ok = True
        except (ToolError, QueryError) as exc:
            result, ok = {"error": str(exc)}, False
        except TypeError as exc:
            result, ok = {"error": f"bad arguments: {exc}"}, False
        except ValueError as exc:
            result, ok = {"error": f"could not read that: {exc}"}, False
        except Exception as exc:  # noqa: BLE001 - the model gets the failure, the viewer an answer
            result, ok = {"error": f"{type(exc).__name__}: {exc}"}, False
        text = json.dumps(result, ensure_ascii=False, separators=(",", ":"), default=str)
        if len(text) > MAX_RESULT_CHARS:
            text = text[:MAX_RESULT_CHARS] + " …[cut: result too long, ask for less]"
        return text, ok
