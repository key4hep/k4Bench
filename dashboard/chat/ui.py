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

A question is answered on a thread of its own (:mod:`chat.answering`), so the
window's runs stay short and a click in it is handled at once. While an answer
is written, a fragment inside the window redraws it every
:data:`LIVE_REFRESH` seconds, and the window shows a Stop button (Escape too)
over the messages, wherever they are scrolled; sending another question stops it
as well. A stopped answer stays in the conversation as far as
it got, marked as stopped. Nothing reruns the page, and nothing the page does
interrupts an answer.

Once an answer is over, a run of the window moves it into the conversation and
drops the redrawing fragment, and its timer with it, so an idle window sends
nothing. A click on Stop is such a run. For an answer that ends by itself, only
a widget's callback can ask for one from inside the fragment, so it is drawn with
a component (:data:`_shown`) that reports back as soon as it is on screen.

The model router (which models are down) and the rate limiter are process-wide
state of their own, not Streamlit caches: the sidebar's "Refresh Data" clears
every cache, and must not hand anyone a fresh question allowance.
"""

from __future__ import annotations

import functools
import logging
import threading
import time

import streamlit as st

from chat.access import (
    CODES,
    IDENTITY_COOKIE,
    INTRANET,
    INTRANET_PATH,
    SSO_CHANNEL,
    SSO_START_PATH,
    signed_in,
    verify_identity,
)
from chat.agent import compact_history
from chat.answering import Answer
from chat.limits import RateLimiter
from chat.llm import ModelRouter
from chat.prompt import system_prompt
from chat.store import DashboardStore
from chat.tools import Toolbox
from chat.view import current_view
from config import ChatConfig, Config

_log = logging.getLogger(__name__)

_OPEN = "chat_open"
#: Which side of the CERN network this session is on, from its last intranet
#: probe: :data:`INSIDE`, :data:`OUTSIDE`, or :data:`UNKNOWN` when the probe
#: was inconclusive (a timeout, a network error, a server error); absent until
#: the first probe answers. Anything but :data:`INSIDE` counts as outside.
_SIDE = "chat_side"
#: When the probe last found the session inside, on :func:`time.monotonic`.
_SIDE_AT = "chat_side_at"
#: Intranet probes this session has drawn, one key each (``k4b_chat_probe_<n>``).
_PROBES = "chat_probes"
#: Inconclusive answers this session's probes have had.
_INCONCLUSIVE = "chat_inconclusive"
#: Whether a probe is drawn and its answer awaited.
_PROBING = "chat_probing"
#: Whether a chat was opened while a probe was awaited, to be logged once it answers.
_OPENED_WHILE_PROBING = "chat_opened_while_probing"
INSIDE, OUTSIDE, UNKNOWN = "inside", "outside", "unknown"
#: When the session's last probe answered, on :func:`time.monotonic`.
_PROBED_AT = "chat_probed_at"
#: Inconclusive probe answers one session may have: after the first, another
#: probe on each opening of the chat, or on any later run of the window
#: :data:`PROBE_RETRY_AFTER` seconds on, until this many.
MAX_PROBES = 3
PROBE_RETRY_AFTER = 10.0
#: Seconds a session found inside counts as inside. After that it may not ask
#: until a new probe finds it inside again: the window's next run draws one,
#: and a question asked meanwhile waits for its answer.
INSIDE_LIFETIME = 3600.0
#: The CERN identity signed in, in this session or by the browser's cookie,
#: and when that stops holding (a Unix time, as the cookie's).
_USER = "chat_user"
_USER_UNTIL = "chat_user_until"
#: Whether the last sign-in in the popup failed.
_SIGN_IN_FAILED = "chat_sign_in_failed"
#: Whether a click has opened the sign-in popup since the chat was last drawn:
#: a sign-in card that appears by itself (a sign-in or an inside status that
#: has run out) opened none.
_POPUP_OPENED = "chat_popup_opened"
_PENDING = "chat_pending"
#: The :class:`chat.answering.Answer` being written, until it is in the conversation.
_ANSWER = "chat_answer"
#: The window fragment's key, by which the answer's fragment reruns it.
_WINDOW = "k4b_chat_window"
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
#: Seconds between redraws of an answer being written.
LIVE_REFRESH = 0.3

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
/* Signing in: a card as tall as its content, not the chat's height. */
.st-key-k4b_chat_panel:has(.st-key-k4b_chat_signin) { height: auto !important; }
.st-key-k4b_chat_signin { padding: 1.4rem 0.6rem 1rem; text-align: center; }
.st-key-k4b_chat_signin_icon p {
    display: flex; align-items: center; justify-content: center;
    width: 3.4rem; height: 3.4rem; margin: 0 0 0.2rem; border-radius: 50%;
    font-size: 1.7rem; line-height: 1;
    background: light-dark(rgba(49, 51, 63, 0.06), rgba(250, 250, 250, 0.08));
}
.st-key-k4b_chat_signin p { margin-bottom: 0; }
.st-key-k4b_chat_signin_note p {
    color: var(--k4b-muted); font-size: 0.9rem; text-align: center; text-wrap: balance;
}
.st-key-k4b_chat_signin .st-key-k4b_chat_sign_in { margin-top: 0.4rem; }
.st-key-k4b_chat_signin [data-testid="stCaptionContainer"] p { text-align: center; text-wrap: balance; }
.st-key-k4b_chat_panel [data-testid="stCaptionContainer"] { font-size: 0.72rem; }
.st-key-k4b_chat_panel > [data-testid="stElementContainer"] [data-testid="stCaptionContainer"] {
    margin: 0;
}
.st-key-k4b_chat_panel > [data-testid="stElementContainer"] [data-testid="stCaptionContainer"] p {
    margin: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.st-key-k4b_chat_messages { border-radius: 0.6rem; height: 100% !important; }
/* The Stop button: a pill over the bottom of the messages, which leave room for
   it below their last line. Its bar, next in the window, takes no height. */
.st-key-k4b_chat_panel > [data-testid="stLayoutWrapper"]:has(> .st-key-k4b_chat_stopbar) {
    position: relative; z-index: 3; height: 0 !important; margin-top: -0.4rem;
}
.st-key-k4b_chat_stop {
    position: absolute; bottom: 0.6rem; left: 50%; transform: translateX(-50%);
    width: max-content !important;
}
.st-key-k4b_chat_panel:has(.st-key-k4b_chat_stop) .st-key-k4b_chat_messages {
    padding-bottom: 3.4rem;
}
.st-key-k4b_chat_stop button {
    min-height: 0; padding: 0.25rem 0.95rem; border-radius: 999px;
    background: light-dark(#ffffff, #1c1e26); box-shadow: 0 4px 14px rgba(0, 0, 0, 0.18);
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
[data-testid="stLayoutWrapper"]:has(> .st-key-k4b_chat_probe_slot),
.st-key-k4b_chat_probe_slot,
[data-testid="stLayoutWrapper"]:has(> .st-key-k4b_chat_quiet),
.st-key-k4b_chat_script, .st-key-k4b_chat_quiet { display: none !important; }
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
#: indicator, which the answer's redraws would otherwise flash, since the page
#: behind the chat is not changing.
_BUSY = '<span class="k4b-chat-busy"></span>'

#: Runs in the page itself (``st.html`` does not iframe it) and installs itself
#: once per browser tab: every redraw of the window finds it already there. The
#: handles are added to the window wherever it is drawn anew. It must not hold
#: a "<" before a letter or "/": the sanitiser drops such a script whole.
_JS = """
<script>
(() => {
  if (window.__k4bChatResize) return;
  window.__k4bChatResize = true;
  const STORE = "k4b-chat-size", PANEL = ".st-key-k4b_chat_panel";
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


#: Draws nothing, and triggers ``shown`` as soon as it is on screen: the event
#: whose callback moves a finished answer into the conversation.
_shown = st.components.v2.component("k4b_chat_shown", js="""
export default function ({ setTriggerValue }) { setTriggerValue("shown", true); }
""")

#: Draws nothing; asks the intranet-only path (:data:`chat.access.INTRANET_PATH`)
#: for a code and triggers ``probed`` with what it got: ``{"code": …}``,
#: ``{"refused": true}`` for a 403, from the dashboard's own endpoint (a request
#: that did not come through the intranet route) or from the router refusing an
#: address outside CERN, or ``{}`` for anything else, from a timeout or a
#: dropped connection (as the router may also treat a request from outside CERN)
#: to a server error.
_probe = st.components.v2.component("k4b_chat_probe", js="""
export default function ({ data, setTriggerValue }) {
  let live = true;
  const abort = new AbortController();
  const timer = setTimeout(() => abort.abort(), 5000);
  fetch(data, { cache: "no-store", credentials: "same-origin", signal: abort.signal })
    .then((response) => {
      if (response.status === 403) return { refused: true };
      if (!response.ok) return {};
      return response.json().then(
        (body) => (body && typeof body.code === "string" ? { code: body.code } : {}),
        () => ({}),
      );
    })
    .catch(() => ({}))
    .then((result) => {
      clearTimeout(timer);
      if (live) setTriggerValue("probed", result);
    });
  return () => { live = false; clearTimeout(timer); abort.abort(); };
}
""")

#: Drawn, hidden, while the session may not ask: a click on the chat button or
#: on the window's sign-in button opens CERN's sign-in in a popup, within the
#: click, as browsers require of a popup. The popup ends by posting on
#: :data:`chat.access.SSO_CHANNEL`; a message for this tab triggers
#: ``signed_in`` with its code, or ``failed``. The tab's id lives in its
#: ``sessionStorage``, so each browser tab has its own.
_sso = st.components.v2.component("k4b_chat_sso", js="""
export default function ({ data, setTriggerValue }) {
  let tab = sessionStorage.getItem("k4b-chat-tab");
  if (!tab) {
    // getRandomValues, unlike randomUUID, needs no secure context.
    tab = Array.from(crypto.getRandomValues(new Uint8Array(16)),
                     (b) => b.toString(16).padStart(2, "0")).join("");
    sessionStorage.setItem("k4b-chat-tab", tab);
  }
  const start = `${data.start}?tab=${encodeURIComponent(tab)}`;
  const onClick = (event) => {
    if (event.target instanceof Element
        && event.target.closest(".st-key-k4b_chat_bubble button, .st-key-k4b_chat_sign_in button")) {
      window.open(start, "k4b-sso", "popup,width=520,height=640")?.focus();
    }
  };
  document.addEventListener("click", onClick, true);
  const channel = new BroadcastChannel(data.channel);
  channel.onmessage = ({ data: message }) => {
    if (!message || message.tab !== tab) return;
    if (message.type === "done" && typeof message.code === "string") {
      setTriggerValue("signed_in", message.code);
    } else if (message.type === "failed") {
      setTriggerValue("failed", true);
    }
  };
  return () => {
    document.removeEventListener("click", onClick, true);
    channel.close();
  };
}
""")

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
    _chat_window(config)


@st.fragment(key=_WINDOW)
def _chat_window(config: Config) -> None:
    chat: ChatConfig = config.chat
    _settle()
    _probe_again_when_due()
    allowed = _allowed(chat)
    # Found inside over an hour ago and being probed again: the chat stays as
    # it is, holding any question, until the probe answers.
    rechecking = not allowed and _rechecking_inside()
    with st.container(key="k4b_chat"):
        with st.container(key="k4b_chat_script"):
            st.html(_JS, unsafe_allow_javascript=True)
            if _probe_due():
                _draw_probe()
            if not allowed and not rechecking and chat.sso is not None:
                _sso(
                    key="k4b_chat_sso", data={"start": SSO_START_PATH, "channel": SSO_CHANNEL},
                    on_signed_in_change=_signed_in, on_failed_change=_sign_in_failed,
                )
        # Outside CERN without a sign-in to offer, there is no chat.
        if not allowed and not rechecking and chat.sso is None:
            return
        if not st.session_state.get(_OPEN):
            st.button(
                "", icon=":material/forum:", type="primary", key="k4b_chat_bubble",
                on_click=_set_open, args=(True,), help="Ask k4Bench AI",
            )
            return
        with st.container(key="k4b_chat_panel"):
            if allowed or rechecking:
                st.session_state.pop(_POPUP_OPENED, None)
                _panel(config)
            else:
                _sign_in_panel()


def _header(*, reset: bool) -> None:
    header = st.container(horizontal=True, vertical_alignment="center", gap="small", wrap=False)
    header.markdown("#### Ask k4Bench AI", width="stretch")
    if reset:
        header.button("", icon=":material/edit_square:", type="tertiary", key="k4b_chat_reset",
                      on_click=_reset, help="New chat")
    header.button("", icon=":material/close:", type="tertiary", key="k4b_chat_close",
                  on_click=_set_open, args=(False,), help="Close")


def _sign_in_panel() -> None:
    """The window for a viewer outside CERN who has not signed in: the click
    that opened it opened CERN's sign-in too (:data:`_sso`)."""
    _header(reset=False)
    with st.container(key="k4b_chat_signin", horizontal_alignment="center", gap="small"):
        with st.container(key="k4b_chat_signin_icon", width="content"):
            st.markdown(":material/lock_person:", width="content")
        st.markdown("**Sign in with your CERN account**", width="content")
        with st.container(key="k4b_chat_signin_note"):
            st.markdown(
                "Outside the CERN network, the chat is open to anyone with a CERN account. "
                "Inside CERN, no sign-in is needed."
            )
        # Its click opens the sign-in through :data:`_sso`, as the chat button's does.
        st.button("Sign in with CERN", icon=":material/login:", type="primary",
                  key="k4b_chat_sign_in", on_click=_sign_in_again, width="stretch")
        if st.session_state.get(_SIGN_IN_FAILED):
            st.warning("Signing in did not work. Please try again.", icon=":material/error:")
        elif st.session_state.get(_POPUP_OPENED):
            st.caption(
                "A CERN sign-in window has opened. Already signed in to CERN? "
                "It closes by itself."
            )
        else:
            st.caption(
                "The button opens a small CERN sign-in window. Already signed in to CERN? "
                "It closes by itself."
            )
    st.caption("AI answers can be wrong, use with caution · Created by Joshua Falco Beirer")


def _panel(config: Config) -> None:
    chat: ChatConfig = config.chat
    transcript, _ = _conversation()

    _header(reset=True)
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
        if not transcript and _ANSWER not in st.session_state:
            with intro.container():
                st.markdown(
                    "Ask about nightly results, regressions and their likely causes, stack "
                    "changes, or what the page shows."
                )
                for i, text in enumerate(SUGGESTIONS):
                    st.button(text, key=f"k4b_chat_suggestion_{i}", on_click=_ask, args=(text,),
                              width="stretch")
    stop_bar = st.container(key="k4b_chat_stopbar")

    question = st.chat_input(
        "Ask about a regression, a night, a release…", max_chars=MAX_QUESTION_CHARS,
        key="k4b_chat_input",
    ) or st.session_state.pop(_PENDING, None)
    st.caption("AI answers can be wrong, use with caution · Created by Joshua Falco Beirer")
    with live:
        if question:
            intro.empty()
            _ask_now(config, chat, question)
        answer = st.session_state.get(_ANSWER)
        if answer is not None:
            with st.chat_message("user"):
                st.markdown(answer.question)
            _live_answer()
    if answer is not None and not answer.progress().done:
        stop_bar.button(
            "Stop", icon=":material/stop_circle:", key="k4b_chat_stop", on_click=answer.stop,
            shortcut="Escape",
        )


def _set_open(value: bool) -> None:
    st.session_state[_OPEN] = value
    if not value:
        return
    # Where the session may not ask, this click has opened the sign-in popup
    # (:data:`_sso`); anywhere else the chat is drawn, which forgets it.
    st.session_state[_POPUP_OPENED] = True
    _recheck_side()
    if _probe_due():
        st.session_state[_OPENED_WHILE_PROBING] = True
    else:
        _log_side()


def _recheck_side() -> None:
    """On opening the chat, probe again at once when the last answer was
    inconclusive (a few times at most) or found the session inside too long ago."""
    side = st.session_state.get(_SIDE)
    if side == UNKNOWN and st.session_state.get(_INCONCLUSIVE, 0) < MAX_PROBES:
        st.session_state[_PROBING] = True
    elif side == INSIDE and not _inside():
        st.session_state[_PROBING] = True


def _draw_probe() -> None:
    """Draw the session's next intranet probe, and await its answer."""
    key = f"k4b_chat_probe_{st.session_state.get(_PROBES, 0)}"
    st.session_state[_PROBING] = True
    _probe(key=key, data=INTRANET_PATH, on_probed_change=functools.partial(_probed, key))


def _probe_again_when_due() -> None:
    """Ask the window to probe again: at once when the session was found
    inside too long ago, and a while after an inconclusive answer (a few
    times at most). Without the second, a viewer outside CERN with no sign-in
    to offer, or with no reason to open the chat, would never be asked again."""
    if st.session_state.get(_PROBING):
        return
    side = st.session_state.get(_SIDE)
    if side == INSIDE and not _inside():
        st.session_state[_PROBING] = True
    elif (side == UNKNOWN and st.session_state.get(_INCONCLUSIVE, 0) < MAX_PROBES
          and time.monotonic() - st.session_state.get(_PROBED_AT, 0.0) >= PROBE_RETRY_AFTER):
        st.session_state[_PROBING] = True


def _inside() -> bool:
    """Whether a probe found the session inside CERN within the last
    :data:`INSIDE_LIFETIME`."""
    return (st.session_state.get(_SIDE) == INSIDE
            and time.monotonic() - st.session_state.get(_SIDE_AT, 0.0) <= INSIDE_LIFETIME)


def _rechecking_inside() -> bool:
    """Whether the session was found inside too long ago and its new probe
    has not answered yet."""
    return (st.session_state.get(_SIDE) == INSIDE and not _inside()
            and bool(st.session_state.get(_PROBING)))


def _probe_due() -> bool:
    """Whether the window draws an intranet probe: before the first answer,
    and when an opening of the chat or a question asked for another."""
    return _SIDE not in st.session_state or bool(st.session_state.get(_PROBING))


def _probed(key: str) -> None:
    """:data:`_probe`'s callback, for the probe drawn as *key*: the session
    is inside CERN when the probe brought back a code the intranet path
    minted, unused and in time; outside when the path refused it; unknown
    otherwise, and then probed again on a later opening of the chat."""
    result = st.session_state[key].get("probed")
    result = result if isinstance(result, dict) else {}
    if CODES.redeem(result.get("code")) == INTRANET:
        side = INSIDE
        st.session_state[_SIDE_AT] = time.monotonic()
    elif result.get("refused") is True:
        side = OUTSIDE
    else:
        side = UNKNOWN
        st.session_state[_INCONCLUSIVE] = st.session_state.get(_INCONCLUSIVE, 0) + 1
    st.session_state[_SIDE] = side
    st.session_state[_PROBED_AT] = time.monotonic()
    st.session_state[_PROBES] = st.session_state.get(_PROBES, 0) + 1
    st.session_state[_PROBING] = False
    if st.session_state.pop(_OPENED_WHILE_PROBING, False):
        _log_side()


def _user(chat: ChatConfig) -> str | None:
    """Who is signed in with CERN: in this session, or by the browser's
    cookie from an earlier one; nobody once that has expired."""
    user = st.session_state.get(_USER)
    if user is not None and time.time() >= st.session_state.get(_USER_UNTIL, 0.0):
        st.session_state.pop(_USER, None)
        st.session_state.pop(_USER_UNTIL, None)
        user = None
    if user is None and chat.sso is not None:
        try:
            cookie = st.context.cookies.get(IDENTITY_COOKIE)
        except Exception:  # noqa: BLE001 - no request context, e.g. in AppTest
            cookie = None
        signed = verify_identity(chat.sso.cookie_secret, cookie)
        if signed is not None:
            user, until = signed
            st.session_state[_USER] = user
            st.session_state[_USER_UNTIL] = until
    return user


def _allowed(chat: ChatConfig) -> bool:
    """Whether this session may ask: found inside CERN lately, or signed in
    with CERN."""
    # The sign-in first, so one that has expired is dropped either way.
    user = _user(chat)
    return _inside() or user is not None


def _signed_in() -> None:
    """:data:`_sso`'s callback for a finished sign-in: the code the popup
    posted names who signed in, once."""
    signed = signed_in(CODES.redeem(st.session_state["k4b_chat_sso"].get("signed_in")))
    if signed is None:
        st.session_state[_SIGN_IN_FAILED] = True
        return
    # As long as the browser's cookie holds.
    st.session_state[_USER], st.session_state[_USER_UNTIL] = signed
    st.session_state.pop(_SIGN_IN_FAILED, None)
    st.session_state[_OPEN] = True
    _log.info("chat: signed in with CERN")


def _sign_in_failed() -> None:
    st.session_state[_SIGN_IN_FAILED] = True


def _sign_in_again() -> None:
    """The sign-in button's callback; its click has opened the popup again."""
    st.session_state.pop(_SIGN_IN_FAILED, None)
    st.session_state[_POPUP_OPENED] = True


def _log_side() -> None:
    """Log which side of the CERN network the chat was opened from."""
    side = st.session_state.get(_SIDE)
    where = {INSIDE: "inside CERN", OUTSIDE: "outside CERN"}.get(
        side, "outside CERN (the intranet probe was inconclusive)")
    if side != INSIDE:
        where += ", signed in" if st.session_state.get(_USER) else ", not signed in"
    _log.info("chat: opened %s", where)


def _ask(question: str) -> None:
    st.session_state[_PENDING] = question


def _reset() -> None:
    answer = st.session_state.pop(_ANSWER, None)
    if answer is not None:
        answer.stop()
    st.session_state[_TRANSCRIPT] = []
    st.session_state[_MESSAGES] = []


def _conversation() -> tuple[list[dict], list[dict]]:
    """The window's transcript and the conversation the model is sent."""
    return st.session_state.setdefault(_TRANSCRIPT, []), st.session_state.setdefault(_MESSAGES, [])


def _settle() -> dict | None:
    """Move the answer, once it is over, into the conversation: the window's
    transcript and the messages the model is sent, both kept bounded (the raw
    tool results are trimmed as they would be for the next question). Returns
    the record it added.

    Between taking the answer and adding it, nothing calls Streamlit, where a
    page interaction could stop the run halfway."""
    answer = st.session_state.get(_ANSWER)
    if answer is None or not answer.progress().done:
        return None
    transcript, messages = _conversation()
    taken = answer.take()
    if taken is not None:
        record, new_messages = taken
        transcript.extend([{"role": "user", "content": answer.question}, record])
        del transcript[:-MAX_TRANSCRIPT]
        messages[:] = compact_history(messages + new_messages)
    st.session_state.pop(_ANSWER, None)
    return taken[0] if taken is not None else None


def _ask_now(config: Config, chat: ChatConfig, question: str) -> None:
    """Start answering *question*, after stopping the answer still being
    written, which this window run then shows as it was stopped."""
    # The input's own limit is the browser's; the server checks it again.
    if len(question) > MAX_QUESTION_CHARS:
        st.warning(f"Please keep questions under {MAX_QUESTION_CHARS} characters.")
        return
    if not _allowed(chat):
        if st.session_state.get(_SIDE) == INSIDE:
            # Found inside too long ago: the question waits for a new probe,
            # drawn here unless the window has drawn it already. Its answer
            # runs the window again, which asks the question then.
            st.session_state[_PENDING] = question
            with st.chat_message("user"):
                st.markdown(question)
            st.caption(":material/hourglass_top: Checking that you are still inside CERN…")
            if not st.session_state.get(_PROBING):
                with st.container(key="k4b_chat_probe_slot"):
                    _draw_probe()
            return
        # Kept, to be asked once the viewer has signed in.
        st.session_state[_PENDING] = question
        st.warning("Outside the CERN network, please sign in with CERN to ask.",
                   icon=":material/login:")
        return
    refusal = _limiter(chat.per_client_hourly, chat.global_hourly).allow(_client_id())
    if refusal:
        st.warning(refusal, icon=":material/hourglass_top:")
        return

    previous = st.session_state.get(_ANSWER)
    if previous is not None:
        previous.stop()
        record = _settle()
        if record is not None:
            with st.chat_message("user"):
                st.markdown(previous.question)
            _show(record)

    view = current_view()
    _, messages = _conversation()
    router = _router(chat.url, chat.api_key, chat.models)
    toolbox = Toolbox(
        DashboardStore(config.data_url, config.cache_dir), dashboard_url=config.dashboard_url,
    )
    history = compact_history(messages)
    # In the session before it starts: storing it is where a page interaction
    # can end this run, which must not leave an answer nobody can stop.
    answer = st.session_state[_ANSWER] = Answer(
        question, view=view.as_dict() if view else None,
    )
    answer.start(router, toolbox, system_prompt(), history)


@st.fragment(run_every=LIVE_REFRESH)
def _live_answer() -> None:
    """The answer being written, redrawn every :data:`LIVE_REFRESH` seconds
    until it is over and the window moves it into the conversation (see the
    module docstring)."""
    answer = st.session_state.get(_ANSWER)
    if answer is None:
        return
    progress = answer.progress()
    if progress.done:
        _show(progress.record)
        with st.container(key="k4b_chat_quiet"):
            _shown(key="k4b_chat_shown", on_shown_change=_rerun_window)
        return
    record = progress.record
    with st.container(key="k4b_chat_quiet"):
        st.html(_BUSY)
    with st.chat_message("assistant"):
        lookups = record["lookups"]
        if lookups or progress.working:
            label = (progress.working + "…" if progress.working
                     else f"{len(lookups)} data lookup{'s' if len(lookups) != 1 else ''}")
            # Not as a context manager, which marks it complete on leaving it.
            status = st.status(label, state="running" if progress.working else "complete")
            for icon, text in lookups:
                status.write(f"{icon} {text}")
        if record["content"]:
            st.markdown(record["content"] + " ▌")
        else:
            st.markdown(_TYPING, unsafe_allow_html=True)
        _footer(record)


def _rerun_window() -> None:
    """:data:`_shown`'s callback: run the window, which moves an answer that is
    over into the conversation and drops the fragment redrawing it."""
    st.rerun(scope=_WINDOW)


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
    """Who is asking, for the rate limits: the CERN identity signed in, else
    the address the request came from: the last hop of ``X-Forwarded-For``,
    which the OpenShift router appends itself (earlier hops are whatever the
    client claimed), else the socket's peer.

    The router may add its hop as a header line of its own, after any the
    client sent, so the lines are read in order and the last hop of the last
    one taken: the first line alone could be the client's.
    """
    user = st.session_state.get(_USER)
    if user is not None:
        return f"sso:{user}"
    try:
        lines = st.context.headers.get_all("X-Forwarded-For")
        peer = st.context.ip_address
    except Exception:  # noqa: BLE001 - no request context, e.g. in AppTest
        return "unknown"
    hops = [hop.strip() for line in lines if isinstance(line, str) for hop in line.split(",")]
    if hops and hops[-1]:
        return hops[-1]
    return peer if isinstance(peer, str) and peer else "unknown"
