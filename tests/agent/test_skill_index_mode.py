"""Platform-aware skill-index mode config resolution."""

from agent.skill_utils import get_skill_index_mode


def test_platform_mode_overrides_global_mode(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "skills:\n"
        "  index_mode: full\n"
        "  platform_index_mode:\n"
        "    discord: names_only\n"
    )

    assert get_skill_index_mode("discord") == "names_only"
    assert get_skill_index_mode("telegram") == "full"


def test_invalid_mode_fails_safe_to_full(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("skills:\n  index_mode: hidden\n")

    assert get_skill_index_mode("discord") == "full"
