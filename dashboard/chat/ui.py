"""The chat window: a round button floating at the bottom right of every page,
opening a small chat window above it.

The window is not modal: the page stays usable while it is open, and the
conversation lives in the session, so closing it and opening it again picks up
where it was. It is a fragment, so a question reruns the window alone, never
the page behind it, and it is drawn after the page, so the view the chat is
told about is the one the viewer has in front of them.

Streamlit has no floating element, so the window is ordinary keyed containers
pinned in place by CSS on their ``st-key-*`` classes (the same hook the
dashboard's global CSS uses), with colours following the viewer's theme.

The model router (which models are down) and the rate limiter are process-wide
state of their own, not Streamlit caches: the sidebar's "Refresh Data" clears
every cache, and must not hand anyone a fresh question allowance.
"""

from __future__ import annotations

import logging
import threading
import time

import streamlit as st

from chat.agent import ToolFinished, ToolStarted, TurnFinished, compact_history, run_turn
from chat.limits import RateLimiter
from chat.llm import ModelFailed, ModelRouter, ModelSelected, NoModelAvailable, TextDelta
from chat.prompt import system_prompt
from chat.store import DashboardStore
from chat.tools import Toolbox
from chat.view import current_view
from config import ChatConfig, Config

_log = logging.getLogger(__name__)

_OPEN = "chat_open"
_PENDING = "chat_pending"
#: What the window shows: ``{"role", "content", "model", "lookups", "notes"}``.
_TRANSCRIPT = "chat_transcript"
#: What the model is sent: the conversation in chat-completions messages.
_MESSAGES = "chat_messages"

MAX_QUESTION_CHARS = 2000
#: Exchanges the window keeps showing; older ones scroll away for good.
MAX_TRANSCRIPT = 40
#: Height of the scrolling message area, in pixels.
MESSAGES_HEIGHT = 430

SUGGESTIONS = (
    "What am I looking at, and is anything unusual?",
    "Why did the latest nightly flag regressions?",
    "What changed in the stack between the last two releases?",
)

_CSS = """
<style>
.st-key-k4b_chat {
    position: fixed; right: 1.5rem; bottom: 1.5rem; z-index: 999990;
    width: auto !important; align-items: flex-end; gap: 0;
}
.st-key-k4b_chat_bubble button {
    width: 3.6rem; height: 3.6rem; min-height: 0; border-radius: 50%; padding: 0;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.28);
}
.st-key-k4b_chat_bubble button span { font-size: 1.7rem; }
.st-key-k4b_chat_panel {
    width: min(27rem, calc(100vw - 2rem)); gap: 0.4rem;
    background: __BG__; border: 1px solid __BORDER__; border-radius: 1rem;
    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.25); padding: 0.7rem 0.9rem 0.6rem;
}
.st-key-k4b_chat_panel h4 { padding: 0; margin: 0; }
.st-key-k4b_chat_panel [data-testid="stCaptionContainer"] { font-size: 0.72rem; }
.st-key-k4b_chat_messages { border-radius: 0.6rem; }
</style>
"""

_THEMES = {
    "dark": {"__BG__": "#0e1117", "__BORDER__": "rgba(250, 250, 250, 0.18)"},
    "light": {"__BG__": "#ffffff", "__BORDER__": "rgba(49, 51, 63, 0.18)"},
}


_SHARED_LOCK = threading.Lock()
_ROUTERS: dict[tuple, ModelRouter] = {}
_LIMITERS: dict[tuple, RateLimiter] = {}


def _router(url: str, api_key: str, models: tuple[str, ...]) -> ModelRouter:
    """One router per process, so every session shares which models are down."""
    with _SHARED_LOCK:
        key = (url, api_key, models)
        if key not in _ROUTERS:
            _ROUTERS[key] = ModelRouter(url=url, api_key=api_key, models=models)
        return _ROUTERS[key]


def _limiter(per_client: int, total: int) -> RateLimiter:
    """One limiter per process, shared by every session."""
    with _SHARED_LOCK:
        key = (per_client, total)
        if key not in _LIMITERS:
            _LIMITERS[key] = RateLimiter(per_client=per_client, total=total)
        return _LIMITERS[key]


def render_chat(config: Config) -> None:
    """The floating chat; nothing without a chat config or a store to read."""
    if config.chat is None or not config.data_url:
        return
    css = _CSS
    for token, value in _THEMES[_theme()].items():
        css = css.replace(token, value)
    st.markdown(css, unsafe_allow_html=True)
    _chat_window(config)


@st.fragment
def _chat_window(config: Config) -> None:
    with st.container(key="k4b_chat"):
        if not st.session_state.get(_OPEN):
            st.button(
                "", icon=":material/forum:", type="primary", key="k4b_chat_bubble",
                on_click=_set_open, args=(True,), help="Ask k4Bench AI",
            )
            return
        with st.container(key="k4b_chat_panel"):
            _panel(config)


def _panel(config: Config) -> None:
    chat: ChatConfig = config.chat
    transcript: list[dict] = st.session_state.setdefault(_TRANSCRIPT, [])

    title, reset, close = st.columns([6, 1, 1], vertical_alignment="center", gap="small")
    title.markdown("#### Ask k4Bench")
    reset.button("", icon=":material/edit_square:", type="tertiary", key="k4b_chat_reset",
                 on_click=_reset, help="New chat")
    close.button("", icon=":material/close:", type="tertiary", key="k4b_chat_close",
                 on_click=_set_open, args=(False,), help="Close")
    view = current_view()
    if view is not None:
        where = " · ".join(filter(None, (view.page, view.section, view.detector, view.sample)))
        st.caption(f"Sees your view: {where}")

    with st.container(height=MESSAGES_HEIGHT, border=True, key="k4b_chat_messages"):
        for record in transcript:
            _show(record)
        # The new exchange is drawn here, below the earlier ones, once the
        # input has said what it is; the suggestions make way for it.
        live = st.container()
        intro = st.empty()
        if not transcript:
            with intro.container():
                st.markdown(
                    "Ask about nightly results, regressions and their likely causes, stack "
                    "changes, or what the page shows."
                )
                for i, text in enumerate(SUGGESTIONS):
                    st.button(text, key=f"k4b_chat_suggestion_{i}", on_click=_ask, args=(text,),
                              width="stretch")

    question = st.chat_input(
        "Ask about a regression, a night, a release…", max_chars=MAX_QUESTION_CHARS,
        key="k4b_chat_input",
    ) or st.session_state.pop(_PENDING, None)
    st.caption("AI answers can be wrong, use with caution · Created by Joshua Falco Beirer")
    if question:
        intro.empty()
        with live:
            _answer(config, chat, question)


def _set_open(value: bool) -> None:
    st.session_state[_OPEN] = value


def _ask(question: str) -> None:
    st.session_state[_PENDING] = question


def _reset() -> None:
    st.session_state[_TRANSCRIPT] = []
    st.session_state[_MESSAGES] = []


def _answer(config: Config, chat: ChatConfig, question: str) -> None:
    # The input's own limit is the browser's; the server checks it again.
    if len(question) > MAX_QUESTION_CHARS:
        st.warning(f"Please keep questions under {MAX_QUESTION_CHARS} characters.")
        return
    refusal = _limiter(chat.per_client_hourly, chat.global_hourly).allow(_client_id())
    if refusal:
        st.warning(refusal, icon=":material/hourglass_top:")
        return

    with st.chat_message("user"):
        st.markdown(question)

    router = _router(chat.url, chat.api_key, chat.models)
    view = current_view()
    toolbox = Toolbox(
        DashboardStore(config.data_url), dashboard_url=config.dashboard_url,
        view=lambda: view.as_dict() if view else None,
    )
    system = system_prompt(view.as_dict() if view else None)
    messages: list[dict] = st.session_state.setdefault(_MESSAGES, [])

    record = {"role": "assistant", "content": "", "model": None, "lookups": [], "notes": []}
    new_messages: list[dict] = []
    with st.chat_message("assistant"):
        steps = st.empty()
        body = st.empty()
        status = None
        text, shown_at = "", 0.0
        try:
            for event in run_turn(router, toolbox, system, compact_history(messages), question):
                if isinstance(event, ModelSelected):
                    text = ""
                    body.empty()
                elif isinstance(event, TextDelta):
                    text += event.text
                    if time.monotonic() - shown_at > 0.08:
                        body.markdown(text + " ▌")
                        shown_at = time.monotonic()
                elif isinstance(event, ModelFailed):
                    record["notes"].append(f"{event.model} did not answer; switched to the next model.")
                    _log.warning("chat: %s failed — %s", event.model, event.reason)
                elif isinstance(event, ToolStarted):
                    if status is None:
                        status = steps.status(event.label + "…", expanded=False)
                    else:
                        status.update(label=event.label + "…", state="running")
                elif isinstance(event, ToolFinished):
                    icon = ":material/check:" if event.ok else ":material/close:"
                    record["lookups"].append((icon, event.label))
                    status.write(f"{icon} {event.label}")
                elif isinstance(event, TurnFinished):
                    record["content"] = event.answer
                    record["model"] = event.model
                    new_messages = event.messages
        except NoModelAvailable as exc:
            _log.error("chat: no model answered — %s", exc)
            if exc.rejected:
                record["content"] = (
                    "This conversation could not be answered, probably because it has grown "
                    "too long. Start a new chat and ask again."
                )
            else:
                record["content"] = (
                    "The AI models are not reachable right now. Please try again in a few minutes."
                )
            record["notes"].append("No model answered.")
        except Exception:  # noqa: BLE001 - the window must survive anything a turn throws
            _log.exception("chat: turn failed")
            record["content"] = "Something went wrong while answering. Please try again."
        if status is not None:
            n = len(record["lookups"])
            status.update(label=f"{n} data lookup{'s' if n != 1 else ''}", state="complete")
        body.markdown(record["content"])
        _footer(record)
    # Kept only once answered: a page interaction that interrupts the answer
    # leaves no question without its answer behind. Both are kept bounded: the
    # raw tool results are trimmed as they would be for the next question.
    transcript = st.session_state[_TRANSCRIPT]
    transcript.extend([{"role": "user", "content": question}, record])
    del transcript[:-MAX_TRANSCRIPT]
    st.session_state[_MESSAGES] = compact_history(messages + new_messages)


def _show(record: dict) -> None:
    with st.chat_message(record["role"]):
        if record.get("lookups"):
            n = len(record["lookups"])
            with st.expander(f"{n} data lookup{'s' if n != 1 else ''}"):
                for icon, label in record["lookups"]:
                    st.write(f"{icon} {label}")
        st.markdown(record["content"])
        if record["role"] == "assistant":
            _footer(record)


def _footer(record: dict) -> None:
    parts = [f"Answered by {record['model']}"] if record.get("model") else []
    parts += record.get("notes", [])
    if parts:
        st.caption(" · ".join(parts))


def _theme() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:  # noqa: BLE001 - no request context, e.g. in AppTest
        return "light"


def _client_id() -> str:
    """The address the request came from: the last hop of ``X-Forwarded-For``,
    which the OpenShift router appends itself (earlier hops are whatever the
    client claimed), else the socket's peer."""
    try:
        forwarded = st.context.headers.get("X-Forwarded-For")
        if isinstance(forwarded, str) and forwarded.strip():
            return forwarded.split(",")[-1].strip()
        peer = st.context.ip_address
        return peer if isinstance(peer, str) and peer else "unknown"
    except Exception:  # noqa: BLE001 - no request context, e.g. in AppTest
        return "unknown"
