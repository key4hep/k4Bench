"""Who may use the chat (:mod:`dashboard.chat.access`): the one-time codes, and
the intranet path that mints them only for what the intranet route forwarded."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("starlette")

_DASHBOARD_DIR = Path(__file__).resolve().parents[2] / "dashboard"
if str(_DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(_DASHBOARD_DIR))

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
