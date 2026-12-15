"""Who may use the chat: everyone inside the CERN network.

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
"""

from __future__ import annotations

import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field

#: Served by the intranet-only route; outside CERN the router refuses it.
INTRANET_PATH = "/sso/intranet"

#: Set to :data:`INTRANET` by the intranet route, deleted by the public one.
ROUTE_HEADER = "X-K4bench-Route"

#: The intranet route's mark, and what a code minted by :func:`intranet`
#: stands for.
INTRANET = "intranet"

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


def routes() -> list:
    """The chat's routes, served beside the Streamlit app (``server.py``)."""
    from starlette.routing import Route

    return [Route(INTRANET_PATH, intranet, methods=["GET"])]
