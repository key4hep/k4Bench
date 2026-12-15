"""Who may use the chat (:mod:`dashboard.chat.access`): the one-time codes, and
the intranet path that mints them only for what the intranet route forwarded."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("starlette")

_DASHBOARD_DIR = Path(__file__).resolve().parents[2] / "dashboard"
if str(_DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(_DASHBOARD_DIR))

import time  # noqa: E402

from starlette.requests import Request  # noqa: E402

from chat import access  # noqa: E402
from chat.access import INTRANET, INTRANET_PATH, ROUTE_HEADER, OneTimeCodes  # noqa: E402


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


# ── one-time codes ───────────────────────────────────────────────────────────


def test_a_code_is_redeemed_once():
    codes = OneTimeCodes()
    code = codes.mint("someone")

    assert codes.redeem(code) == "someone"
    assert codes.redeem(code) is None


def test_codes_are_distinct_and_unguessable_in_length():
    codes = OneTimeCodes()
    minted = {codes.mint("x") for _ in range(100)}

    assert len(minted) == 100
    assert all(len(c) >= 43 for c in minted)


@pytest.mark.parametrize("code", ["", "nope", None, 42, ["a"]])
def test_an_unknown_code_is_nobody(code):
    assert OneTimeCodes().redeem(code) is None


def test_an_expired_code_is_nobody_and_gone():
    clock = _Clock()
    codes = OneTimeCodes(lifetime=10, clock=clock)
    code = codes.mint("someone")

    clock.now += 10

    assert codes.redeem(code) is None
    assert codes.redeem(code) is None


def test_minting_drops_the_expired_codes():
    clock = _Clock()
    codes = OneTimeCodes(lifetime=10, clock=clock)
    for _ in range(5):
        codes.mint("old")
    clock.now += 11
    fresh = codes.mint("new")

    assert list(codes._codes) == [fresh]


def test_beyond_its_capacity_the_oldest_codes_go():
    codes = OneTimeCodes(capacity=3)
    first, second, *rest = [codes.mint(str(i)) for i in range(5)]

    assert codes.redeem(first) is None
    assert codes.redeem(second) is None
    assert [codes.redeem(c) for c in rest] == ["2", "3", "4"]


# ── the intranet path ────────────────────────────────────────────────────────


def _get(headers=(), method="GET"):
    request = Request({
        "type": "http", "method": method, "path": INTRANET_PATH, "query_string": b"",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers],
    })
    return asyncio.run(access.intranet(request))


def test_what_the_intranet_route_forwarded_gets_an_intranet_code(monkeypatch):
    codes = OneTimeCodes()
    monkeypatch.setattr(access, "CODES", codes)

    response = _get([(ROUTE_HEADER, INTRANET)])

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert codes.redeem(json.loads(response.body)["code"]) == INTRANET


@pytest.mark.parametrize("headers", [
    [],
    [(ROUTE_HEADER, "public")],
    [(ROUTE_HEADER, "")],
    [(ROUTE_HEADER, "Intranet")],
    # A client's copy beside the route's mark: the public route deletes every
    # copy, so two mean the request did not come through the intranet route.
    [(ROUTE_HEADER, INTRANET), (ROUTE_HEADER, INTRANET)],
])
def test_anything_else_is_refused_and_mints_nothing(monkeypatch, headers):
    codes = OneTimeCodes()
    monkeypatch.setattr(access, "CODES", codes)

    response = _get(headers)

    assert response.status_code == 403
    assert response.headers["cache-control"] == "no-store"
    assert not codes._codes


def test_the_intranet_path_is_one_get_route():
    (route,) = access.routes()

    assert route.path == INTRANET_PATH
    assert route.methods == {"GET", "HEAD"}


def test_the_routes_send_the_mark_only_through_the_intranet_route():
    import yaml

    openshift = Path(__file__).resolve().parents[2] / "openshift"
    public = yaml.safe_load((openshift / "route.yaml").read_text())
    intranet = yaml.safe_load((openshift / "route-intranet.yaml").read_text())

    assert public["spec"]["httpHeaders"]["actions"]["request"] == [
        {"name": ROUTE_HEADER, "action": {"type": "Delete"}},
    ]
    assert intranet["spec"]["httpHeaders"]["actions"]["request"] == [
        {"name": ROUTE_HEADER, "action": {"type": "Set", "set": {"value": INTRANET}}},
    ]
    assert intranet["spec"]["host"] == public["spec"]["host"]
    assert intranet["spec"]["path"] == INTRANET_PATH
    assert intranet["spec"]["to"] == public["spec"]["to"]
    # The public route lifts the PaaS's intranet-only restriction; the
    # intranet route must not.
    assert "haproxy.router.openshift.io/ip_whitelist" in public["metadata"]["annotations"]
    assert "haproxy.router.openshift.io/ip_whitelist" not in (
        intranet["metadata"].get("annotations") or {}
    )


# ── the identity cookie ──────────────────────────────────────────────────────

_SECRET = "s" * 40

#: The cookie is signed with itsdangerous, a dashboard requirement that CI's
#: Key4hep environment does not have.
needs_itsdangerous = pytest.mark.skipif(
    importlib.util.find_spec("itsdangerous") is None, reason="itsdangerous is not installed",
)


@needs_itsdangerous
def test_an_identity_cookie_names_who_signed_in_and_until_when():
    sub, until = access.verify_identity(_SECRET, access.sign_identity(_SECRET, "jdoe"))

    assert sub == "jdoe"
    assert abs(until - (time.time() + access.IDENTITY_LIFETIME)) < 5


@needs_itsdangerous
@pytest.mark.parametrize("value", [None, "", 42, "not-a-cookie", "signed with another secret"])
def test_a_cookie_that_does_not_verify_names_nobody(value):
    if value == "signed with another secret":
        value = access.sign_identity("t" * 40, "jdoe")
    assert access.verify_identity(_SECRET, value) is None


@needs_itsdangerous
def test_a_tampered_cookie_names_nobody():
    value = access.sign_identity(_SECRET, "jdoe")
    tampered = value[:-2] + ("AA" if value[-2:] != "AA" else "BB")

    assert access.verify_identity(_SECRET, tampered) is None


@needs_itsdangerous
def test_an_old_cookie_names_nobody(monkeypatch):
    value = access.sign_identity(_SECRET, "jdoe")
    monkeypatch.setattr(access, "IDENTITY_LIFETIME", -1)

    assert access.verify_identity(_SECRET, value) is None


@pytest.mark.parametrize(("identity", "expected"), [
    ("sso:1700000000:jdoe", ("jdoe", 1700000000.0)),
    ("sso:1700000000:a:b", ("a:b", 1700000000.0)),
    ("sso:1700000000:", None), ("sso:soon:jdoe", None), ("sso:jdoe", None), ("sso:", None),
    (INTRANET, None), (None, None), ("jdoe", None),
])
def test_only_a_sign_in_code_names_someone(identity, expected):
    assert access.signed_in(identity) == expected


def test_a_sign_in_code_names_who_and_until_when(codes):
    assert access.signed_in(codes.redeem(access.sign_in_code("jdoe", 1700000000.5))) == (
        "jdoe", 1700000000.0)


# ── the sign-in routes ───────────────────────────────────────────────────────


class _CernSignIn:
    """CERN's side of the sign-in, stubbed: a redirect that stores a state in
    the popup's session, and a token for the matching state only."""

    def __init__(self):
        self.token = {"userinfo": {"sub": "jdoe"}}
        self.redirect_uris = []

    async def authorize_redirect(self, request, redirect_uri):
        from starlette.responses import RedirectResponse

        request.session["state"] = "s1"
        self.redirect_uris.append(redirect_uri)
        return RedirectResponse("https://auth.cern.ch/auth?state=s1", status_code=302)

    async def authorize_access_token(self, request):
        from authlib.integrations.starlette_client import OAuthError

        if request.session.get("state") != request.query_params.get("state"):
            raise OAuthError("mismatching_state")
        return self.token


@pytest.fixture
def cern(monkeypatch):
    pytest.importorskip("authlib")
    import authlib.integrations.starlette_client as starlette_client

    sign_in = _CernSignIn()
    registered = {}

    class _OAuth:
        def register(self, name, **kwargs):
            registered[name] = kwargs
            setattr(self, name, sign_in)

    monkeypatch.setattr(starlette_client, "OAuth", _OAuth)
    sign_in.registered = registered
    return sign_in


@pytest.fixture
def codes(monkeypatch):
    codes = OneTimeCodes()
    monkeypatch.setattr(access, "CODES", codes)
    return codes


def _sso(url="https://dash"):
    from config import SsoConfig

    return SsoConfig(client_id="dash", client_secret="cs", cookie_secret=_SECRET, dashboard_url=url)


def _client(sso):
    """Requests to the chat's routes, as ``server.py`` serves them."""
    httpx2 = pytest.importorskip("httpx2")
    from starlette.applications import Starlette

    app = Starlette(routes=access.routes(sso))
    return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="https://dash")


def _requests(sso, *calls):
    """Each ``(path, headers)`` in *calls*, in order, in one client; a call
    may be a function of the responses so far."""
    async def run():
        responses = []
        async with _client(sso) as client:
            for call in calls:
                path, headers = call(responses) if callable(call) else call
                responses.append(await client.get(path, headers=headers))
        return responses

    return asyncio.run(run())


def _cookies(response):
    """The response's cookies: name to ``(value, attributes)``, attribute
    names lowercased."""
    found = {}
    for header in response.headers.get_list("set-cookie"):
        first, *attributes = [part.strip() for part in header.split(";")]
        name, _, value = first.partition("=")
        found[name] = (value, {a.partition("=")[0].lower(): a.partition("=")[2] for a in attributes})
    return found


def _message(response):
    """What the popup's page posts to the dashboard's tabs."""
    import re

    (payload,) = re.findall(r"channel\.postMessage\((.*)\);", response.text)
    return json.loads(payload)


def _session_cookie(response):
    value, _ = _cookies(response)["k4b_sso"]
    return {"cookie": f"k4b_sso={value}"}


def test_the_start_sends_the_popup_to_cerns_sign_in(cern):
    (response,) = _requests(_sso(), ("/sso/start?tab=abc", {}))

    assert response.status_code == 302
    assert response.headers["location"].startswith("https://auth.cern.ch/")
    assert cern.redirect_uris == ["https://dash/sso/callback"]
    assert cern.registered["cern"]["server_metadata_url"] == access.CERN_OIDC_METADATA
    assert cern.registered["cern"]["client_kwargs"] == {"scope": "openid"}
    _, attributes = _cookies(response)["k4b_sso"]
    assert attributes["path"] == "/sso"
    assert attributes["samesite"] == "lax"
    assert {"httponly", "secure"} <= attributes.keys()


def test_a_finished_sign_in_posts_a_code_for_the_tab_and_sets_the_cookie(cern, codes):
    start, back = _requests(
        _sso(),
        ("/sso/start?tab=abc", {}),
        lambda done: ("/sso/callback?state=s1&code=c", _session_cookie(done[0])),
    )

    assert back.status_code == 200
    assert back.headers["cache-control"] == "no-store"
    message = _message(back)
    assert message["type"] == "done" and message["tab"] == "abc"
    sub, until = access.signed_in(codes.redeem(message["code"]))
    assert sub == "jdoe"
    assert abs(until - (time.time() + access.IDENTITY_LIFETIME)) < 5
    assert "window.close();" in back.text
    value, attributes = _cookies(back)[access.IDENTITY_COOKIE]
    assert access.verify_identity(_SECRET, value)[0] == "jdoe"
    assert attributes["path"] == "/"
    assert attributes["max-age"] == str(access.IDENTITY_LIFETIME)
    assert attributes["samesite"] == "lax"
    assert {"httponly", "secure"} <= attributes.keys()


def test_a_callback_whose_state_does_not_match_fails_and_stays_open(cern, codes):
    _, back = _requests(
        _sso(),
        ("/sso/start?tab=abc", {}),
        lambda done: ("/sso/callback?state=forged&code=c", _session_cookie(done[0])),
    )

    assert back.status_code == 200
    assert _message(back) == {"type": "failed", "tab": "abc"}
    assert "window.close();" not in back.text
    assert access.IDENTITY_COOKIE not in _cookies(back)
    assert not codes._codes


def test_a_sign_in_that_cannot_start_fails_in_the_popup(cern, codes):
    async def unreachable(request, redirect_uri):
        raise TimeoutError("auth.cern.ch metadata timed out")

    cern.authorize_redirect = unreachable
    (response,) = _requests(_sso(), ("/sso/start?tab=abc", {}))

    assert response.status_code == 200
    assert _message(response) == {"type": "failed", "tab": "abc"}
    assert "window.close();" not in response.text


def test_a_callback_without_the_popups_session_fails(cern, codes):
    (back,) = _requests(_sso(), ("/sso/callback?state=s1&code=c", {}))

    assert _message(back) == {"type": "failed", "tab": ""}
    assert access.IDENTITY_COOKIE not in _cookies(back)


def test_a_sign_in_that_names_nobody_fails(cern, codes):
    cern.token = {"userinfo": {}}
    _, back = _requests(
        _sso(),
        ("/sso/start?tab=abc", {}),
        lambda done: ("/sso/callback?state=s1&code=c", _session_cookie(done[0])),
    )

    assert _message(back)["type"] == "failed"
    assert access.IDENTITY_COOKIE not in _cookies(back)


def test_a_browser_already_signed_in_skips_cerns_sign_in(cern, codes):
    cookie = {"cookie": f"{access.IDENTITY_COOKIE}={access.sign_identity(_SECRET, 'jdoe')}"}
    (response,) = _requests(_sso(), ("/sso/start?tab=abc", cookie))

    assert response.status_code == 200
    assert cern.redirect_uris == []
    message = _message(response)
    assert message["type"] == "done" and message["tab"] == "abc"
    # Signed in as long as the cookie holds, not afresh.
    assert access.signed_in(codes.redeem(message["code"])) == (
        "jdoe", float(int(access.verify_identity(_SECRET, cookie["cookie"].split("=", 1)[1])[1])))
    assert access.IDENTITY_COOKIE not in _cookies(response)


@pytest.mark.parametrize("tab", ["<script>", '"x"', "</script><script>alert(1)</script>", "a" * 65, ""])
def test_a_tab_that_is_not_an_id_is_dropped(cern, codes, tab):
    from urllib.parse import quote

    cookie = {"cookie": f"{access.IDENTITY_COOKIE}={access.sign_identity(_SECRET, 'jdoe')}"}
    (response,) = _requests(_sso(), (f"/sso/start?tab={quote(tab)}", cookie))

    assert _message(response)["tab"] == ""
    assert "</script><script>" not in response.text


def test_no_markup_in_a_message_can_end_the_popups_script():
    response = access._popup_page({"type": "x", "tab": "</script><!--&"}, "t", close=False)

    assert response.body.decode().count("</script>") == 1
    assert "<!--" not in response.body.decode()


def test_over_plain_http_the_cookies_are_not_marked_secure(cern, codes):
    start, back = _requests(
        _sso("http://localhost:8501"),
        ("/sso/start?tab=abc", {}),
        lambda done: ("/sso/callback?state=s1&code=c", _session_cookie(done[0])),
    )

    assert cern.redirect_uris == ["http://localhost:8501/sso/callback"]
    assert "secure" not in _cookies(start)["k4b_sso"][1]
    assert "secure" not in _cookies(back)[access.IDENTITY_COOKIE][1]


def test_the_sign_in_leaves_the_intranet_path_alone(cern):
    marked, unmarked = _requests(
        _sso(), (INTRANET_PATH, {ROUTE_HEADER: INTRANET}), (INTRANET_PATH, {}),
    )

    assert marked.status_code == 200 and "code" in marked.json()
    assert unmarked.status_code == 403
    assert "k4b_sso" not in _cookies(marked)


def test_without_a_sign_in_only_the_intranet_path_is_served():
    (route,) = access.routes(None)

    assert route.path == INTRANET_PATH
