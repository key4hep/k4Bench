"""The chat window: a round button floating at the bottom right of every page,
opening a small chat window above it.

The window is not modal: the page stays usable while it is open, and the
conversation lives in the session, so closing it and opening it again picks up
where it was. It is a fragment, so a question reruns the window alone, never
the page behind it, and it is drawn after the page, so the view the chat is
told about is the one the viewer has in front of them.

Streamlit has no floating element, so the window is ordinary keyed containers
pinned in place by CSS on their ``st-key-*`` classes (the same hook the
dashboard's global CSS uses), with colours following the viewer's theme
through the ``color-scheme`` Streamlit sets on the app.

The window's size is the browser's business, held in two CSS variables on the
document root, outside anything Streamlit redraws: the viewer drags its left
edge, top edge or top-left corner to resize it (anchored bottom right, it grows
up and to the left), the browser remembers that size, and a double-click on a
handle goes back to the default size. A table wider than the window scrolls
sideways inside it.

A pill floating over the bottom of the messages stops an answer, and so does
Escape in the window or sending another question. A click inside a fragment
waits for the fragment's run to end, so the pill clicks a hidden button drawn
by the page itself, whose rerun Streamlit lets interrupt the answer at its next
Streamlit call. The model's stream is read on a thread of its own
(:func:`chat.llm.in_background`), so the answer makes such calls even while a
model thinks. What was written by then stays in the conversation, marked as
stopped; so does an answer a page interaction interrupts.

The model router (which models are down) and the rate limiter are process-wide
state of their own, not Streamlit caches: the sidebar's "Refresh Data" clears
every cache, and must not hand anyone a fresh question allowance.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import streamlit as st

from chat.agent import ToolFinished, ToolStarted, TurnFinished, compact_history, run_turn
from chat.limits import RateLimiter
from chat.llm import (
    ModelFailed, ModelRouter, ModelSelected, NoModelAvailable, TextDelta, in_background,
)
from chat.prompt import system_prompt
from chat.store import DashboardStore
from chat.tools import Toolbox
from chat.view import current_view
from config import ChatConfig, Config

_log = logging.getLogger(__name__)

_OPEN = "chat_open"
_PENDING = "chat_pending"
#: The question being answered, its record so far and whether the exchange is
#: kept yet: still there unkept when a run starts, the answer was stopped.
_LIVE = "chat_live"
#: What the window shows: ``{"role", "content", "model", "lookups", "notes"}``.
_TRANSCRIPT = "chat_transcript"
#: What the model is sent: the conversation in chat-completions messages.
_MESSAGES = "chat_messages"

MAX_QUESTION_CHARS = 2000
#: Exchanges the window keeps showing; older ones scroll away for good.
MAX_TRANSCRIPT = 40
#: Makes the message area a scrolling one; the CSS then stretches it to fill
#: whatever height the window has.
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
    position: relative;
    width: min(var(--k4b-chat-w, 27rem), calc(100vw - 2rem)) !important;
    --k4b-panel-h: min(var(--k4b-chat-h, 38rem), calc(100vh - 3rem));
    height: var(--k4b-panel-h) !important;
    gap: 0.4rem; flex-wrap: nowrap;
    /* Only a window squeezed below what its controls need ever scrolls. */
    overflow-x: hidden; overflow-y: auto;
    --k4b-border: light-dark(rgba(49, 51, 63, 0.18), rgba(250, 250, 250, 0.18));
    --k4b-muted: light-dark(rgba(49, 51, 63, 0.6), rgba(250, 250, 250, 0.6));
    background: light-dark(#ffffff, #0e1117); border: 1px solid var(--k4b-border); border-radius: 1rem;
    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.25); padding: 0.7rem 0.9rem 0.6rem;
    transition: width 0.2s ease, height 0.2s ease;
}
.st-key-k4b_chat_panel,
.st-key-k4b_chat > [data-testid="stLayoutWrapper"]:has(> .st-key-k4b_chat_panel) {
    flex: none !important;
}
.k4b-chat-resizing .st-key-k4b_chat_panel { transition: none; }
.k4b-chat-resizing, .k4b-chat-resizing * { user-select: none !important; }
.st-key-k4b_chat_panel > * { flex-shrink: 0; }
.st-key-k4b_chat_panel > [data-testid="stLayoutWrapper"]:has(> .st-key-k4b_chat_messages) {
    flex: 1 1 0 !important; height: auto !important; min-height: 3rem;
}
/* A long question scrolls inside its box rather than pushing the send button
   out of the window: the box gets at most what the header, captions, the
   input's own controls and a few lines of messages (16rem together) leave. */
.st-key-k4b_chat_panel textarea {
    max-height: max(1.5rem, min(calc(var(--k4b-panel-h) * 0.3), calc(var(--k4b-panel-h) - 16rem))) !important;
    overflow-y: auto !important;
}
.st-key-k4b_chat_panel h4 { padding: 0; margin: 0; }
.st-key-k4b_chat_panel [data-testid="stCaptionContainer"] { font-size: 0.72rem; }
.st-key-k4b_chat_panel > [data-testid="stElementContainer"] [data-testid="stCaptionContainer"] {
    margin: 0;
}
.st-key-k4b_chat_panel > [data-testid="stElementContainer"] [data-testid="stCaptionContainer"] p {
    margin: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.st-key-k4b_chat_messages { border-radius: 0.6rem; height: 100% !important; }
/* The stop pill floats over the bottom of the messages, taking no room. */
.st-key-k4b_chat_panel > [data-testid="stLayoutWrapper"]:has(> .st-key-k4b_chat_stopbar),
.st-key-k4b_chat_stopbar {
    position: relative; height: 0 !important; min-height: 0; margin-top: -0.4rem;
    overflow: visible; z-index: 3;
}
.st-key-k4b_chat_stopbar [data-testid="stElementContainer"] {
    position: absolute; bottom: 0.6rem; left: 50%; transform: translateX(-50%); width: auto !important;
}
.k4b-chat-stop {
    display: inline-flex; align-items: center; gap: 0.5rem; white-space: nowrap;
    padding: 0.32rem 0.95rem 0.32rem 0.75rem; border-radius: 999px;
    border: 1px solid var(--k4b-border); background: light-dark(#ffffff, #1c1e26); color: inherit;
    font: inherit; font-size: 0.82rem; font-weight: 500; cursor: pointer;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.18);
    transition: background 0.15s ease, border-color 0.15s ease, transform 0.1s ease;
}
.k4b-chat-stop:hover { background: light-dark(#f2f3f6, #272a35); border-color: var(--k4b-muted); }
.k4b-chat-stop:active { transform: scale(0.96); }
.k4b-chat-stop:focus-visible { outline: 2px solid var(--k4b-muted); outline-offset: 2px; }
.k4b-chat-stop:disabled { cursor: default; opacity: 0.65; transform: none; }
.k4b-chat-stop-icon {
    width: 0.62rem; height: 0.62rem; border-radius: 2px; background: currentColor; flex: none;
}
.st-key-k4b_chat_messages table {
    display: block; width: max-content; max-width: 100%; overflow-x: auto;
}
.st-key-k4b_chat_messages :is(th, td) { white-space: nowrap; }
.k4b-chat-edge { position: absolute; z-index: 2; touch-action: none; }
.k4b-chat-edge-left { left: 0; top: 1rem; bottom: 1rem; width: 7px; cursor: ew-resize; }
.k4b-chat-edge-top { top: 0; left: 1rem; right: 1rem; height: 7px; cursor: ns-resize; }
.k4b-chat-edge-corner {
    left: 0; top: 0; width: 1.3rem; height: 1.3rem; cursor: nwse-resize;
    color: var(--k4b-border); transition: color 0.15s ease;
}
.k4b-chat-edge-corner::before {
    content: ""; position: absolute; left: 6px; top: 6px; width: 7px; height: 7px;
    border-left: 2px solid currentColor; border-top: 2px solid currentColor; border-top-left-radius: 3px;
}
.k4b-chat-edge-corner:hover, .k4b-chat-resizing .k4b-chat-edge-corner { color: var(--k4b-muted); }
[data-testid="stLayoutWrapper"]:has(> .st-key-k4b_chat_script),
[data-testid="stLayoutWrapper"]:has(> .st-key-k4b_chat_quiet),
[data-testid="stLayoutWrapper"]:has(> .st-key-k4b_chat_stopper),
.st-key-k4b_chat_script, .st-key-k4b_chat_quiet, .st-key-k4b_chat_stopper {
    display: none !important;
}
body:has(.k4b-chat-busy) [data-testid="stStatusWidget"] { visibility: hidden; }
.k4b-typing { display: inline-flex; gap: 0.3rem; align-items: center; height: 1.6rem; }
.k4b-typing span {
    width: 0.45rem; height: 0.45rem; border-radius: 50%; background: var(--k4b-muted);
    animation: k4b-typing 1.2s ease-in-out infinite;
}
.k4b-typing span:nth-child(2) { animation-delay: 0.15s; }
.k4b-typing span:nth-child(3) { animation-delay: 0.3s; }
@keyframes k4b-typing {
    0%, 60%, 100% { opacity: 0.25; transform: translateY(0); }
    30% { opacity: 1; transform: translateY(-0.25rem); }
}
@media (prefers-reduced-motion: reduce) { .k4b-typing span { animation: none; opacity: 0.6; } }
</style>
"""

#: Shown in the answer's place until its first words arrive.
_TYPING = '<div class="k4b-typing" aria-label="Thinking"><span></span><span></span><span></span></div>'
#: Present while a question is being answered: hides the page's own "running"
#: indicator, since the page behind the chat is not changing.
_BUSY = '<span class="k4b-chat-busy"></span>'
#: Shown while a question is being answered; the script below makes it stop
#: the answer.
_STOP = (
    '<button type="button" class="k4b-chat-stop" title="Stop the answer (Esc)">'
    '<span class="k4b-chat-stop-icon"></span>Stop</button>'
)
#: What the model is told of an answer the viewer stopped.
_STOPPED_NOTE = "[The viewer stopped this answer here.]"

#: Runs in the page itself (``st.html`` does not iframe it) and installs itself
#: once per browser tab: every redraw of the window finds it already there. The
#: handles are added to the window wherever it is drawn anew. While an answer is
#: written, the stop pill, Escape in the window and sending another question
#: click the page's hidden stop button. It must not hold a "<" before a letter
#: or "/": the sanitiser drops such a script whole.
_JS = """
<script>
(() => {
  if (window.__k4bChatResize) return;
  window.__k4bChatResize = true;
  const STORE = "k4b-chat-size", PANEL = ".st-key-k4b_chat_panel";
  const PILL = ".k4b-chat-stop", STOPPER = ".st-key-k4b_chat_stopper button";
  const root = document.documentElement;
  const rem = () => parseFloat(getComputedStyle(root).fontSize) || 16;
  const size = (v) => (typeof v === "number" && v > 0 ? v : null);
  const load = () => {
    try {
      const s = JSON.parse(localStorage.getItem(STORE)) || {};
      return { w: size(s.w), h: size(s.h) };
    } catch (e) { return { w: null, h: null }; }
  };
  // The size the viewer dragged to, in pixels, each side on its own: null is
  // the default. Dragging one edge keeps what was chosen for the other.
  let chosen = load();

  const apply = () => {
    for (const [name, value] of [["--k4b-chat-w", chosen.w], ["--k4b-chat-h", chosen.h]]) {
      if (value) root.style.setProperty(name, value + "px");
      else root.style.removeProperty(name);
    }
  };
  const save = () => {
    try {
      if (chosen.w || chosen.h) localStorage.setItem(STORE, JSON.stringify(chosen));
      else localStorage.removeItem(STORE);
    } catch (e) {}
  };

  let dragging = false;  // one drag at a time, by the pointer that started it
  const startDrag = (ev, dx, dy) => {
    const grip = ev.currentTarget, panel = grip.closest(PANEL), id = ev.pointerId;
    if (!panel || ev.button !== 0 || dragging) return;
    ev.preventDefault();
    dragging = true;
    const x0 = ev.clientX, y0 = ev.clientY, w0 = panel.offsetWidth, h0 = panel.offsetHeight;
    const clamp = (v, lo, hi) => Math.round(Math.max(lo, Math.min(hi, v)));
    const move = (e) => {
      if (e.pointerId !== id) return;
      chosen = {
        w: dx ? clamp(w0 + x0 - e.clientX, 18 * rem(), window.innerWidth - 2 * rem()) : chosen.w,
        h: dy ? clamp(h0 + y0 - e.clientY, 20 * rem(), window.innerHeight - 3 * rem()) : chosen.h,
      };
      apply();
    };
    // However the drag ends (released, cancelled, the window closed under
    // the pointer, the tab losing focus), it ends once and leaves nothing behind.
    const ENDS = ["pointerup", "pointercancel", "blur"];
    let done = false;
    const end = (e) => {
      if (done || (e && e.pointerId !== undefined && e.pointerId !== id)) return;
      done = true;
      dragging = false;
      window.removeEventListener("pointermove", move);
      for (const type of ENDS) window.removeEventListener(type, end);
      grip.removeEventListener("lostpointercapture", end);
      root.classList.remove("k4b-chat-resizing");
      save();
    };
    window.addEventListener("pointermove", move);
    for (const type of ENDS) window.addEventListener(type, end);
    grip.addEventListener("lostpointercapture", end);
    root.classList.add("k4b-chat-resizing");
    grip.setPointerCapture(ev.pointerId);
  };

  const reset = () => {
    chosen = { w: null, h: null };
    save();
    apply();
  };

  const addHandles = (panel) => {
    if (panel.querySelector(":scope > .k4b-chat-edge")) return;
    for (const [side, dx, dy] of [["left", 1, 0], ["top", 0, 1], ["corner", 1, 1]]) {
      const el = document.createElement("div");
      el.className = "k4b-chat-edge k4b-chat-edge-" + side;
      el.title = "Drag to resize · double-click for the default size";
      el.addEventListener("pointerdown", (ev) => startDrag(ev, dx, dy));
      el.addEventListener("dblclick", reset);
      panel.appendChild(el);
    }
  };

  // Once per answer: the pill then says the stop is on its way, which takes
  // the page's rerun.
  const stop = () => {
    const pill = document.querySelector(PILL), button = document.querySelector(STOPPER);
    if (!pill || pill.disabled || !button) return;
    pill.disabled = true;
    pill.lastChild.textContent = "Stopping…";
    button.click();
  };
  const inPanel = (el, sel) => !!(el && el.closest && el.closest(PANEL + (sel ? " " + sel : "")));
  document.addEventListener("click", (ev) => {
    if (inPanel(ev.target, PILL) || inPanel(ev.target, '[data-testid="stChatInputSubmitButton"]')) stop();
  }, true);
  document.addEventListener("keydown", (ev) => {
    if (!document.querySelector(PILL) || !inPanel(ev.target)) return;
    const asking = ev.key === "Enter" && !ev.isComposing
      && !(ev.shiftKey || ev.ctrlKey || ev.metaKey || ev.altKey)
      && ev.target.tagName === "TEXTAREA" && ev.target.value.trim();
    if (ev.key === "Escape" || asking) stop();
  }, true);

  let pending = null;
  const check = () => {
    pending = null;
    const panel = document.querySelector(PANEL);
    if (panel) addHandles(panel);
  };
  const schedule = () => { if (!pending) pending = setTimeout(check, 120); };
  new MutationObserver(schedule).observe(document.body, { childList: true, subtree: true });
  apply();
  schedule();
})();
</script>
"""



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
    st.markdown(_CSS, unsafe_allow_html=True)
    # Drawn by the page, outside the window's fragment, so that its click
    # interrupts an answer (see the module docstring); hidden, the window's
    # stop pill clicks it.
    with st.container(key="k4b_chat_stopper"):
        st.button("Stop", key="k4b_chat_stop")
    _chat_window(config)


@st.fragment
def _chat_window(config: Config) -> None:
    _keep_stopped_answer()
    with st.container(key="k4b_chat"):
        with st.container(key="k4b_chat_script"):
            st.html(_JS, unsafe_allow_javascript=True)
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

    header = st.container(horizontal=True, vertical_alignment="center", gap="small", wrap=False)
    header.markdown("#### Ask k4Bench AI", width="stretch")
    header.button("", icon=":material/edit_square:", type="tertiary", key="k4b_chat_reset",
                  on_click=_reset, help="New chat")
    header.button("", icon=":material/close:", type="tertiary", key="k4b_chat_close",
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
    with st.container(key="k4b_chat_stopbar"):
        stop_slot = st.empty()

    question = st.chat_input(
        "Ask about a regression, a night, a release…", max_chars=MAX_QUESTION_CHARS,
        key="k4b_chat_input",
    ) or st.session_state.pop(_PENDING, None)
    st.caption("AI answers can be wrong, use with caution · Created by Joshua Falco Beirer")
    if question:
        intro.empty()
        with live:
            _answer(config, chat, question, stop_slot)


def _set_open(value: bool) -> None:
    st.session_state[_OPEN] = value


def _ask(question: str) -> None:
    st.session_state[_PENDING] = question


def _reset() -> None:
    st.session_state[_TRANSCRIPT] = []
    st.session_state[_MESSAGES] = []
    st.session_state.pop(_LIVE, None)


def _keep_stopped_answer() -> None:
    """Keep the answer the last run was stopped in, as far as it got: in the
    window, marked as stopped, and for the model, so a follow-up can refer to
    it. An answer kept before the stop landed stays as it was answered."""
    live = st.session_state.get(_LIVE)
    if live is None:
        return
    transcript, messages = _conversation()
    if not live["kept"]:
        question, record = live["question"], live["record"]
        partial = record["content"].strip()
        record = {**record, "content": partial or "*Stopped before any answer was written.*",
                  "model": None,
                  "notes": [*record["notes"], "Stopped"] if partial else record["notes"]}
        _keep(live, transcript, messages, record, [
            {"role": "user", "content": question},
            {"role": "assistant",
             "content": f"{partial}\n\n{_STOPPED_NOTE}" if partial else _STOPPED_NOTE},
        ])
    st.session_state.pop(_LIVE, None)


def _conversation() -> tuple[list[dict], list[dict]]:
    """The window's transcript and the conversation the model is sent."""
    return st.session_state.setdefault(_TRANSCRIPT, []), st.session_state.setdefault(_MESSAGES, [])


def _keep(
    live: dict, transcript: list[dict], messages: list[dict], record: dict,
    new_messages: list[dict],
) -> None:
    """Add *live*'s exchange to *transcript* and *messages* (see
    :func:`_conversation`), once, both kept bounded: the raw tool results are
    trimmed as they would be for the next question.

    It changes the two lists in place and makes no Streamlit call: reading or
    writing the session state is where Streamlit can stop a run, and a stop
    landing halfway would keep the exchange twice, or not at all."""
    if live["kept"]:
        return
    transcript.extend([{"role": "user", "content": live["question"]}, record])
    del transcript[:-MAX_TRANSCRIPT]
    messages[:] = compact_history(messages + new_messages)
    live["kept"] = True


def _checkpoint() -> None:
    """Somewhere Streamlit may stop the run: it checks for an interrupting
    rerun whenever the session state is read."""
    _ = _OPEN in st.session_state


@dataclass(frozen=True)
class _Interruptible:
    """*router*, its streams read on a thread of their own so that the window's
    run reaches :func:`_checkpoint` while a model thinks."""

    router: ModelRouter

    def complete(self, *args, **kwargs):
        stop = threading.Event()
        return in_background(
            self.router.complete(*args, **kwargs, cancelled=stop), _checkpoint, stop=stop,
        )


def _answer(config: Config, chat: ChatConfig, question: str, stop_slot) -> None:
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
        DashboardStore(config.data_url, config.cache_dir), dashboard_url=config.dashboard_url,
        view=lambda: view.as_dict() if view else None,
    )
    system = system_prompt(view.as_dict() if view else None)
    transcript, messages = _conversation()

    record = {"role": "assistant", "content": "", "model": None, "lookups": [], "notes": []}
    new_messages: list[dict] = []
    # Until it is answered: a stop leaves it here for the next run to keep.
    live = {"question": question, "record": record, "kept": False}
    st.session_state[_LIVE] = live
    stop_slot.html(_STOP)
    with st.chat_message("assistant"):
        steps = st.empty()
        body = st.empty()
        # The readers the tools call show the page's loading spinners where
        # they are called from: here, out of sight; the dots speak for them.
        quiet = st.empty()
        body.markdown(_TYPING, unsafe_allow_html=True)
        status = None
        turn = None
        text, shown_at = "", 0.0
        try:
            with quiet.container(key="k4b_chat_quiet"):
                st.html(_BUSY)
                turn = run_turn(
                    _Interruptible(router), toolbox, system, compact_history(messages), question,
                )
                for event in turn:
                    if isinstance(event, ModelSelected):
                        text = record["content"] = ""
                        body.markdown(_TYPING, unsafe_allow_html=True)
                    elif isinstance(event, TextDelta):
                        text += event.text
                        record["content"] = text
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
        finally:
            if turn is not None:
                turn.close()
            toolbox.close()
        # Kept before anything else is drawn: a stop landing in the drawing
        # below must not turn the finished answer into a stopped one.
        _keep(live, transcript, messages, record, new_messages)
        quiet.empty()
        if status is not None:
            n = len(record["lookups"])
            status.update(label=f"{n} data lookup{'s' if n != 1 else ''}", state="complete")
        body.markdown(record["content"])
        _footer(record)
    stop_slot.empty()
    st.session_state.pop(_LIVE, None)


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
