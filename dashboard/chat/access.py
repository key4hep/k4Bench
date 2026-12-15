"""Who may use the chat: everyone inside the CERN network, and anyone outside
it who signs in with CERN's single sign-on.

CERN's PaaS decides what "inside" is. Its router keeps a route reachable from
the CERN network only, unless the route lifts that restriction; the dashboard's
route lifts it, and a second route on the same host, for :data:`INTRANET_PATH`
only, keeps it (``openshift/route-intranet.yaml``). A request that reaches
:func:`intranet` therefore came from inside CERN, and its answer, a one-time
code, is how the browser shows a session that it is inside: the session
redeems the code (:data:`CODES`), so the browser cannot just claim it.

Should the intranet route ever be missing, the public route would serve its
path too, to anyone. So the intranet route marks the requests it forwards with
:data:`ROUTE_HEADER` set to :data:`INTRANET`, the public route deletes that
header from every request, whoever sent it, and :func:`intranet` answers only
a request that carries the mark: without the intranet route nobody is inside.

The codes live in the process, so a code is redeemable only by a session on the
pod that minted it. That holds with the Deployment's single replica; with more,
the two routes would not share the router's stickiness cookie, and a probe could
reach another pod than the session's websocket.

Signing in happens in a popup, so the page behind it never reloads.
:data:`SSO_START_PATH` sends the popup to CERN's sign-in (OpenID Connect,
through Authlib), which returns it to :data:`SSO_CALLBACK_PATH`. Someone already
signed in to CERN sees the popup close by itself. The callback mints a code for
the identity and hands it to the dashboard's tabs over a ``BroadcastChannel``:
only pages of this origin in this browser can read it, so a sign-in link sent
to someone else cannot sign the sender in. The tab that opened the popup
redeems it. The callback also sets :data:`IDENTITY_COOKIE`, signed with the
cookie secret, which spares later sessions of the same browser the popup for
:data:`IDENTITY_LIFETIME`.
"""

from __future__ import annotations

import json
import logging
import re
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from config import SsoConfig

_log = logging.getLogger(__name__)

#: Served by the intranet-only route; outside CERN the router refuses it.
INTRANET_PATH = "/sso/intranet"

#: Set to :data:`INTRANET` by the intranet route, deleted by the public one.
ROUTE_HEADER = "X-K4bench-Route"

#: The intranet route's mark, and what a code minted by :func:`intranet`
#: stands for.
INTRANET = "intranet"

#: Where the sign-in popup starts, and where CERN's sign-in sends it back.
SSO_START_PATH = "/sso/start"
SSO_CALLBACK_PATH = "/sso/callback"

#: CERN's OpenID Connect provider.
CERN_OIDC_METADATA = "https://auth.cern.ch/auth/realms/cern/.well-known/openid-configuration"

#: What a code minted for a signed-in person stands for: this, then when their
#: sign-in stops holding (whole Unix seconds), a colon, and their CERN identity
#: (the ID token's ``sub``).
SSO_PREFIX = "sso:"

#: The channel the popup tells the dashboard's tabs it is done on.
SSO_CHANNEL = "k4b-sso"

#: The cookie naming who signed in, and how long it holds, in seconds.
IDENTITY_COOKIE = "k4b_chat_id"
IDENTITY_LIFETIME = 30 * 24 * 3600
_IDENTITY_SALT = "k4b-chat-id"

#: The popup's own cookie, for the sign-in in progress only.
_SESSION_COOKIE = "k4b_sso"
_SESSION_LIFETIME = 600

#: What a tab's id may look like; anything else is dropped.
_TAB = re.compile(r"[A-Za-z0-9_-]{1,64}")

#: How long a code can be redeemed, in seconds.
CODE_LIFETIME = 120.0

#: Codes held at once; beyond it the oldest are dropped.
MAX_CODES = 1000


@dataclass
class OneTimeCodes:
    """Random codes, each standing for an identity until it is redeemed once
    or expires. Held in the process, shared by every session."""

    lifetime: float = CODE_LIFETIME
    capacity: int = MAX_CODES
    clock: Callable[[], float] = time.monotonic
    _codes: OrderedDict[str, tuple[str, float]] = field(
        default_factory=OrderedDict, init=False, repr=False,
    )
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def mint(self, identity: str) -> str:
        """A new code standing for *identity*."""
        code = secrets.token_urlsafe(32)
        with self._lock:
            now = self.clock()
            self._expire(now)
            self._codes[code] = (identity, now + self.lifetime)
            while len(self._codes) > self.capacity:
                self._codes.popitem(last=False)
        return code

    def redeem(self, code: object) -> str | None:
        """The identity *code* stands for, once; ``None`` for a code that is
        unknown, expired or already redeemed."""
        if not isinstance(code, str):
            return None
        with self._lock:
            entry = self._codes.pop(code, None)
        if entry is None:
            return None
        identity, expires = entry
        return identity if self.clock() < expires else None

    def _expire(self, now: float) -> None:
        # Codes are minted in time order, so the expired ones are the oldest.
        while self._codes:
            code, (_, expires) = next(iter(self._codes.items()))
            if expires > now:
                break
            del self._codes[code]


CODES = OneTimeCodes()


async def intranet(request):
    """A code that shows a session it is inside CERN, for a request the
    intranet route forwarded; anything else is refused."""
    from starlette.responses import JSONResponse, Response

    if request.headers.getlist(ROUTE_HEADER) != [INTRANET]:
        return Response(status_code=403, headers={"Cache-Control": "no-store"})
    return JSONResponse({"code": CODES.mint(INTRANET)}, headers={"Cache-Control": "no-store"})


def sign_identity(secret: str, sub: str) -> str:
    """The value of :data:`IDENTITY_COOKIE` for *sub*."""
    from itsdangerous import URLSafeTimedSerializer

    return URLSafeTimedSerializer(secret, salt=_IDENTITY_SALT).dumps({"sub": sub})


def verify_identity(secret: str, value: object) -> tuple[str, float] | None:
    """Who *value*, a :data:`IDENTITY_COOKIE`, says signed in, and when that
    stops holding (a Unix time, :data:`IDENTITY_LIFETIME` after signing in);
    ``None`` when it is missing, tampered with, signed with another secret,
    or older than that."""
    from itsdangerous import BadData, URLSafeTimedSerializer

    if not isinstance(value, str) or not value:
        return None
    try:
        payload, signed_at = URLSafeTimedSerializer(secret, salt=_IDENTITY_SALT).loads(
            value, max_age=IDENTITY_LIFETIME, return_timestamp=True,
        )
    except BadData:
        return None
    sub = payload.get("sub") if isinstance(payload, dict) else None
    if not isinstance(sub, str) or not sub:
        return None
    return sub, signed_at.timestamp() + IDENTITY_LIFETIME


def sign_in_code(sub: str, until: float) -> str:
    """A code standing for *sub* signed in until *until* (a Unix time)."""
    return CODES.mint(f"{SSO_PREFIX}{int(until)}:{sub}")


def signed_in(identity: str | None) -> tuple[str, float] | None:
    """The CERN identity a redeemed code stands for, and until when (a Unix
    time); ``None`` when it stands for none (unknown, or an intranet code)."""
    if identity is None or not identity.startswith(SSO_PREFIX):
        return None
    until, _, sub = identity[len(SSO_PREFIX):].partition(":")
    if not until.isdigit() or not sub:
        return None
    return sub, float(until)


def _tab(value: object) -> str:
    return value if isinstance(value, str) and _TAB.fullmatch(value) else ""


def _popup_page(message: dict, text: str, *, close: bool):
    """The page the popup ends on: it posts *message* to the dashboard's tabs
    and shows *text*; closes itself when *close*."""
    from starlette.responses import HTMLResponse

    # Within a <script>, "</script>" or "<!--" in a value would end it early.
    payload = (json.dumps(message).replace("<", "\\u003c").replace(">", "\\u003e")
               .replace("&", "\\u0026"))
    closing = "window.close();" if close else ""
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>k4Bench sign-in</title></head>
<body style="font-family: sans-serif; margin: 2rem;"><p>{text}</p>
<script>
const channel = new BroadcastChannel({json.dumps(SSO_CHANNEL)});
channel.postMessage({payload});
channel.close();
{closing}
</script></body></html>
"""
    return HTMLResponse(page, headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})


def _signed_in_page(tab: str, sub: str, until: float):
    return _popup_page(
        {"type": "done", "tab": tab, "code": sign_in_code(sub, until)},
        "Signed in. You can close this window.", close=True,
    )


def _failed_page(tab: str):
    return _popup_page(
        {"type": "failed", "tab": tab},
        "Signing in with CERN did not work. Close this window and try again from the chat.",
        close=False,
    )


def sso_app(sso: SsoConfig):
    """The sign-in's routes under ``/sso``, with the cookie that keeps a
    sign-in in progress scoped to them."""
    from authlib.integrations.starlette_client import OAuth
    from starlette.applications import Starlette
    from starlette.middleware import Middleware
    from starlette.middleware.sessions import SessionMiddleware
    from starlette.routing import Route

    oauth = OAuth()
    oauth.register(
        name="cern",
        client_id=sso.client_id,
        client_secret=sso.client_secret,
        server_metadata_url=CERN_OIDC_METADATA,
        client_kwargs={"scope": "openid"},
    )

    async def start(request):
        """Off to CERN's sign-in; straight to the end when this browser's
        cookie already names someone, as for a tab opened before it signed in."""
        tab = _tab(request.query_params.get("tab"))
        signed = verify_identity(sso.cookie_secret, request.cookies.get(IDENTITY_COOKIE))
        if signed is not None:
            return _signed_in_page(tab, *signed)
        request.session["tab"] = tab
        try:
            return await oauth.cern.authorize_redirect(request, sso.redirect_uri)
        except Exception as exc:  # noqa: BLE001 - e.g. CERN's provider metadata unreachable
            _log.warning("chat: CERN sign-in could not start — %s", exc)
            return _failed_page(tab)

    async def callback(request):
        """Back from CERN's sign-in: the identity, checked by Authlib (state,
        nonce and the ID token's signature), becomes a code and a cookie."""
        tab = _tab(request.session.pop("tab", ""))
        try:
            token = await oauth.cern.authorize_access_token(request)
        except Exception as exc:  # noqa: BLE001 - any failure is a failed sign-in
            _log.warning("chat: CERN sign-in failed — %s", exc)
            return _failed_page(tab)
        sub = (token.get("userinfo") or {}).get("sub")
        if not isinstance(sub, str) or not sub:
            _log.warning("chat: CERN sign-in returned no identity")
            return _failed_page(tab)
        response = _signed_in_page(tab, sub, time.time() + IDENTITY_LIFETIME)
        response.set_cookie(
            IDENTITY_COOKIE, sign_identity(sso.cookie_secret, sub), max_age=IDENTITY_LIFETIME,
            path="/", secure=sso.secure, httponly=True, samesite="lax",
        )
        return response

    return Starlette(
        routes=[
            Route(SSO_START_PATH.removeprefix("/sso"), start, methods=["GET"]),
            Route(SSO_CALLBACK_PATH.removeprefix("/sso"), callback, methods=["GET"]),
        ],
        middleware=[Middleware(
            SessionMiddleware, secret_key=sso.cookie_secret, session_cookie=_SESSION_COOKIE,
            max_age=_SESSION_LIFETIME, path="/sso", same_site="lax", https_only=sso.secure,
        )],
    )


def routes(sso: SsoConfig | None = None) -> list:
    """The chat's routes, served beside the Streamlit app (``server.py``):
    the intranet path, and the sign-in's when *sso* is set."""
    from starlette.routing import Mount, Route

    # The intranet path comes first: the sign-in's mount takes all of /sso.
    found = [Route(INTRANET_PATH, intranet, methods=["GET"])]
    if sso is not None:
        found.append(Mount("/sso", app=sso_app(sso)))
    return found
