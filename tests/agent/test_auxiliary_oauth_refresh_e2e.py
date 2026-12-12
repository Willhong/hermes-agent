"""Auxiliary OAuth routes must spend a refreshed token, not a peeked one.

Regression for the Codex auxiliary 401 loop: ``_get_cached_client()``
forwarded a **read-only peeked** pool token as ``explicit_api_key``.
``CredentialPool.peek()`` calls ``_available_entries()`` with the default
``refresh=False``, so it neither refreshes an expiring access token nor
rotates away from one — unlike ``select()``, which passes ``refresh=True``.

Handing that value to ``resolve_provider_client()`` makes
``_build_codex_client()`` take its ``if explicit_api_key:`` branch and skip
``_select_pool_entry()`` entirely, pinning the request (and its retry) to a
stale credential.

These tests drive the real pool: a real ``auth.json`` under a temp
``HERMES_HOME``, the real ``CredentialPool``, the real
``resolve_provider_client()`` / ``_build_codex_client()`` chain.  Only two
external boundaries are stubbed — the network token-refresh round trip and
the OpenAI SDK constructor — so the test can observe which token would
actually be spent on the wire.
"""

from __future__ import annotations

import base64
import json
import time

import pytest


def _jwt(exp_offset_seconds: int, marker: str) -> str:
    """Build an unsigned JWT whose ``exp`` is offset from now."""

    def _part(payload: dict) -> str:
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    header = _part({"alg": "none", "typ": "JWT"})
    body = _part(
        {
            "exp": int(time.time()) + exp_offset_seconds,
            "iat": int(time.time()) - 3600,
            "marker": marker,
            "https://api.openai.com/auth": {"chatgpt_account_id": "acct-test"},
        }
    )
    return f"{header}.{body}.{marker}"


EXPIRED_TOKEN = _jwt(-3600, "expired")
REFRESHED_TOKEN = _jwt(7200, "refreshed")


@pytest.fixture()
def codex_pool_home(tmp_path, monkeypatch):
    """A temp HERMES_HOME whose pool holds one EXPIRED Codex OAuth entry."""
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    (hermes_home / "auth.json").write_text(
        json.dumps(
            {
                "version": 1,
                "providers": {},
                "credential_pool": {
                    "openai-codex": [
                        {
                            "id": "cred-under-test",
                            "provider": "openai-codex",
                            "auth_type": "oauth",
                            "source": "device_code",
                            "access_token": EXPIRED_TOKEN,
                            "refresh_token": "refresh-token-under-test",
                            "account_id": "acct-test",
                            "last_status": "ok",
                            "priority": 0,
                        }
                    ]
                },
            },
            indent=2,
        )
    )
    (hermes_home / "config.yaml").write_text("model:\n  provider: anthropic\n")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    return hermes_home


def _spend_token(monkeypatch) -> dict:
    """Resolve a Codex aux client and report the token it would spend.

    Stubs only the two external boundaries: the refresh network call and the
    OpenAI SDK constructor.  Everything between them is production code.
    """
    import agent.auxiliary_client as aux
    import hermes_cli.auth as auth_mod

    observed: dict = {"refresh_called": False, "token": None}

    # Stub the refresh POST itself, not CredentialPool internals: the pool
    # defers Codex refreshes outside its lock and commits the rotated pair
    # before re-selecting, so a stub above that layer never reaches the pool.
    def fake_refresh_post(access_token, refresh_token, **_kw):
        observed["refresh_called"] = True
        return {"access_token": REFRESHED_TOKEN, "refresh_token": refresh_token + "-next"}

    def fake_openai_client(*args, **kwargs):
        observed.setdefault("token", None)
        if observed["token"] is None:
            observed["token"] = kwargs.get("api_key")

        class _StubSDKClient:
            api_key = kwargs.get("api_key")
            base_url = kwargs.get("base_url")

        return _StubSDKClient()

    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", fake_refresh_post)
    monkeypatch.setattr(aux, "_create_openai_client", fake_openai_client)
    monkeypatch.setattr(aux, "_codex_cloudflare_headers", lambda *a, **k: {})

    aux.shutdown_cached_clients()
    try:
        aux._get_cached_client("openai-codex", "gpt-5.5")
    finally:
        aux.shutdown_cached_clients()
    return observed


def test_pool_setup_really_loads_an_expired_oauth_entry(codex_pool_home):
    """Guard the fixture: a silently empty pool would make the test vacuous."""
    import agent.credential_pool as cp

    pool = cp.load_pool("openai-codex")
    assert pool.has_credentials()
    entry = pool.peek()
    assert entry is not None
    assert entry.auth_type == "oauth"
    # peek() is read-only: it hands back the expired token untouched.
    assert entry.access_token == EXPIRED_TOKEN


def test_expiring_oauth_token_is_refreshed_before_it_is_spent(
    codex_pool_home, monkeypatch
):
    """The end-to-end contract: an expired pool token must never reach the wire.

    Pre-fix this spent EXPIRED_TOKEN and never invoked refresh at all, which
    is the production 401 ("Could not parse your authentication token").
    """
    observed = _spend_token(monkeypatch)

    assert observed["token"] != EXPIRED_TOKEN, (
        "the expired peeked token was spent — the OAuth refresh path was "
        "bypassed, which reproduces the auxiliary Codex 401 loop"
    )
    assert observed["refresh_called"], (
        "CredentialPool.select()'s refresh path was never reached"
    )
    assert observed["token"] == REFRESHED_TOKEN


def test_api_key_pool_entry_still_bypasses_env_first_entry_bias(
    tmp_path, monkeypatch
):
    """The original peek shortcut must stay intact for API-key pools.

    ``resolve_api_key_provider_credentials`` prefers env vars, so after key #1
    is marked exhausted a retry would otherwise pull key #1 back out of the
    environment and fail again.  Pinning the pool's rotated key is the fix for
    that, and it must survive the OAuth carve-out.
    """
    import agent.auxiliary_client as aux

    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    (hermes_home / "auth.json").write_text(
        json.dumps(
            {
                "version": 1,
                "providers": {},
                "credential_pool": {
                    "openrouter": [
                        {
                            "id": "orexh1",
                            "provider": "openrouter",
                            "auth_type": "api_key",
                            "source": "manual",
                            "access_token": "sk-or-exhausted",
                            "last_status": "exhausted",
                            "last_status_at": time.time(),
                            "priority": 0,
                        },
                        {
                            "id": "orhea1",
                            "provider": "openrouter",
                            "auth_type": "api_key",
                            "source": "manual",
                            "access_token": "sk-or-rotated",
                            "last_status": "ok",
                            "priority": 1,
                        },
                    ]
                },
            },
            indent=2,
        )
    )
    (hermes_home / "config.yaml").write_text("model:\n  provider: anthropic\n")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-exhausted")

    observed: dict = {"token": None}

    def fake_openai_client(*args, **kwargs):
        if observed["token"] is None:
            observed["token"] = kwargs.get("api_key")

        class _StubSDKClient:
            api_key = kwargs.get("api_key")
            base_url = kwargs.get("base_url")

        return _StubSDKClient()

    monkeypatch.setattr(aux, "_create_openai_client", fake_openai_client)

    aux.shutdown_cached_clients()
    try:
        aux._get_cached_client("openrouter", "test-model")
    finally:
        aux.shutdown_cached_clients()

    assert observed["token"] == "sk-or-rotated", (
        "the API-key peek shortcut regressed: the exhausted env-var key was "
        "used instead of the pool's rotated key"
    )
