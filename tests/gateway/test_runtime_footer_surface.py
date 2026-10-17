"""The runtime footer keys a LOCAL session on its real surface (``acp``), not ``cli``."""
from __future__ import annotations

from types import SimpleNamespace

from gateway.config import Platform
from gateway.run_turn_persistence import GatewayTurnPersistenceMixin
from gateway.runtime_footer import build_footer_line


def _key(policy):
    from gateway import session_policy
    runner = GatewayTurnPersistenceMixin.__new__(GatewayTurnPersistenceMixin)
    source = SimpleNamespace(platform=Platform.LOCAL)
    orig = session_policy.policy_for_source
    session_policy.policy_for_source = lambda _r, _s: policy
    try:
        return runner._hmwa_footer_platform_key(source, lambda p: "cli" if p == Platform.LOCAL else p.value)
    finally:
        session_policy.policy_for_source = orig


def test_acp_session_keys_footer_on_acp():
    assert _key(SimpleNamespace(platform="acp")) == "acp"


def test_no_policy_falls_back_to_platform_key():
    assert _key(None) == "cli"


def test_policy_lookup_error_falls_back():
    from gateway import session_policy
    runner = GatewayTurnPersistenceMixin.__new__(GatewayTurnPersistenceMixin)
    orig = session_policy.policy_for_source

    def boom(_r, _s):
        raise RuntimeError("storage_unavailable")

    session_policy.policy_for_source = boom
    try:
        key = runner._hmwa_footer_platform_key(SimpleNamespace(platform=Platform.LOCAL), lambda _p: "cli")
    finally:
        session_policy.policy_for_source = orig
    assert key == "cli"


def test_acp_override_off_keeps_cli_on():
    user = {"display": {"runtime_footer": {"enabled": True},
                        "platforms": {"acp": {"runtime_footer": {"enabled": False}}}}}
    def line(platform_key: str) -> str:
        return build_footer_line(user_config=user, platform_key=platform_key, model="claude-opus-5-5",
                                 context_tokens=10, context_length=100, cwd="/tmp")

    assert line("acp") == ""
    assert line("cli") != ""
