"""Hosted-service upkeep must not block other conversations on profile file reads."""
import threading
from types import SimpleNamespace

import pytest


@pytest.mark.asyncio
async def test_hosted_service_prepares_the_owning_profile_off_loop(tmp_path, monkeypatch):
    from agent.secret_scope import current_secret_scope
    from gateway import session_hosted_transport
    from gateway.session_hosted_service import ensure_hosted_service
    from hermes_constants import get_hermes_home_override
    from terminal_backends import terminal_scope

    profile = tmp_path / "worker"
    profile.mkdir()
    (profile / ".env").write_text("HOSTED_SCOPE_PROBE=worker\n", encoding="utf-8")
    (profile / "config.yaml").write_text("terminal:\n  backend: local\n", encoding="utf-8")
    service = SimpleNamespace(_transport_installed=False, attest=lambda *args: None)
    runner = SimpleNamespace(config=SimpleNamespace(multiplex_profiles=True),
                             session_control_server=None)
    authority = SimpleNamespace(profile_id=str(profile), runner=runner, hosted_room_service=service)
    runner.session_authority = authority
    loop_thread = threading.get_ident()
    build_threads, installed = [], []
    real_build = terminal_scope.build_profile_terminal_scope

    def build(*args, **kwargs):
        build_threads.append(threading.get_ident())
        return real_build(*args, **kwargs)

    def install(*args, **kwargs):
        installed.append((get_hermes_home_override(), current_secret_scope()["HOSTED_SCOPE_PROBE"]))

    monkeypatch.setattr(terminal_scope, "build_profile_terminal_scope", build)
    monkeypatch.setattr(session_hosted_transport, "install_hosted_transport", install)
    before = get_hermes_home_override(), current_secret_scope()

    assert await ensure_hosted_service(runner) is service
    assert installed == [(str(profile), "worker")]
    assert build_threads and loop_thread not in build_threads
    assert (get_hermes_home_override(), current_secret_scope()) == before

    build_threads.clear()
    assert await ensure_hosted_service(runner) is service
    assert not build_threads, "an already-prepared service must not reread profile files every tick"
    assert len(installed) == 1
