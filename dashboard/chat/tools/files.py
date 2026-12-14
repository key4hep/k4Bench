"""Any directory or file of the store: listed, sliced, grepped. Bounded in
size, never executing anything."""

from __future__ import annotations

import io
import json
import re

from chat.tools.base import MAX_RESULT_CHARS, Context, Tool, ToolError, clean, obj


#: The most bytes read of one store file: whole JSON documents up to this
#: size can be sliced; larger ones, and text, are read only this far.
MAX_FILE_BYTES = 16 * 1024 * 1024
#: Bytes read of a text file when only its head is wanted.
TEXT_HEAD_BYTES = 2 * 1024 * 1024
MAX_GREP_LINES = 80
#: A grep looks for at most this many plain strings, in at most this much of
#: each line: plain strings, because the pattern comes from a model anyone can
#: talk to, and a pathological regular expression would stall the dashboard.
MAX_GREP_TERMS = 8
MAX_GREP_LINE_CHARS = 2000
MAX_LISTING = 200

_SAFE_PATH = re.compile(r"^[A-Za-z0-9._\-+=@,/]*$")


def browse_store(ctx: Context, path: str = "") -> dict:
    path = store_path(path)
    dirs, files = ctx.store.list_dir(path)
    return clean({
        "path": path or "/", "directories": dirs[:MAX_LISTING], "files": files[:MAX_LISTING],
        "truncated": len(dirs) > MAX_LISTING or len(files) > MAX_LISTING or None,
    })


def read_store_file(
    ctx: Context, path: str, json_path: str | None = None, grep: str | None = None,
    max_chars: int = 8000,
) -> dict:
    path = store_path(path)
    if not path or path.endswith("/"):
        raise ToolError("give a file path; use browse_store for directories")
    max_chars = max(500, min(int(max_chars), MAX_RESULT_CHARS - 1000))
    is_json = path.endswith(".json")
    data, truncated = ctx.store.read_file(path, MAX_FILE_BYTES if (is_json or grep) else TEXT_HEAD_BYTES)
    if is_json:
        if truncated:
            raise ToolError(f"{path} is larger than {MAX_FILE_BYTES // 2**20} MB")
        doc = select(json.loads(data), json_path)
        text = json.dumps(doc, ensure_ascii=False, default=str)
        if len(text) <= max_chars:
            return {"path": path, "json_path": json_path, "content": doc}
        return {"path": path, "json_path": json_path, "too_large_chars": len(text),
                "outline": outline(doc),
                "hint": "select a smaller part with json_path, e.g. a key or a list index"}
    text = data.decode("utf-8", errors="replace")
    if grep:
        terms = [t.strip().lower() for t in grep.split("|") if t.strip()][:MAX_GREP_TERMS]
        if not terms:
            raise ToolError("grep needs some text to look for")
        n, hits = 0, []
        for i, line in enumerate(io.StringIO(text), 1):
            if any(t in line[:MAX_GREP_LINE_CHARS].lower() for t in terms):
                n += 1
                if len(hits) < MAX_GREP_LINES:
                    hits.append(f"{i}: {line.rstrip()[:300]}")
        return clean({"path": path, "grep": terms, "n_matches": n,
                       "lines": hits, "file_truncated": truncated or None})
    lines = text.count("\n")
    return clean({
        "path": path, "content": text[:max_chars],
        "shown_chars": min(len(text), max_chars), "lines_read": lines,
        "more": (truncated or len(text) > max_chars) or None,
    })


def store_path(raw: str | None) -> str:
    """A store-relative path, or :class:`ToolError` for one that leaves the store."""
    path = (raw or "").strip()
    path = re.sub(r"^https?://[^/]+/?", "", path).lstrip("/")
    if not _SAFE_PATH.match(path) or any(part in ("..", ".") for part in path.split("/")):
        raise ToolError(f"not a store path: {raw!r}")
    return path


def select(doc, json_path: str | None):
    if not json_path:
        return doc
    parts = [p for p in re.split(r"[./]", json_path.replace("[", ".").replace("]", "")) if p]
    for part in parts:
        if isinstance(doc, list):
            try:
                doc = doc[int(part)]
            except (ValueError, IndexError) as exc:
                raise ToolError(f"{part!r} is not an index of a list of {len(doc)}") from exc
        elif isinstance(doc, dict):
            if part not in doc:
                raise ToolError(f"no key {part!r}; keys here: {list(doc)[:40]}")
            doc = doc[part]
        else:
            raise ToolError(f"cannot select {part!r} inside a {type(doc).__name__}")
    return doc


def outline(doc, depth: int = 2):
    if isinstance(doc, dict):
        if depth == 0:
            return f"object with {len(doc)} keys"
        return {k: outline(v, depth - 1) for k, v in list(doc.items())[:40]}
    if isinstance(doc, list):
        first = outline(doc[0], depth - 1) if doc and depth else None
        return {"list_of": len(doc), "first": first} if first is not None else f"list of {len(doc)}"
    if isinstance(doc, str) and len(doc) > 80:
        return doc[:80] + "…"
    return doc


BROWSE_STORE = Tool(
    "browse_store",
    "List one directory of the run store. Layout: "
    "runs/{suite}/{concept}/{detector}/{platform}/{stack}/{sample}/{date}/, "
    "reports/{suite}/{night}/, reproducers/{suite}/, inputs/{suite}/{concept}/{detector}/. "
    "Listings can take up to 30 s; prefer the curated tools when they answer.",
    obj({"path": {"type": "string", "description": "store-relative, '' for the root"}}),
    lambda a: f"Listing {a.get('path') or 'the store root'}",
    browse_store,
)


READ_STORE_FILE = Tool(
    "read_store_file",
    "Read one store file. JSON: give json_path (e.g. 'groups.0.verdicts.3') to select a "
    "part; a large selection comes back as an outline to drill into. Text and logs: give "
    "grep for the lines containing it (plain text, case-insensitive; separate "
    "alternatives with |, e.g. 'G4Exception|FATAL'), else the head comes back.",
    obj({
        "path": {"type": "string"},
        "json_path": {"type": "string"},
        "grep": {"type": "string"},
        "max_chars": {"type": "integer", "description": "default 8000"},
    }, ["path"]),
    lambda a: f"Reading {a.get('path', '')}",
    read_store_file,
)
