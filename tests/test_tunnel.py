"""Tunnel is opt-in only; ssh config is idempotent and non-destructive."""

from __future__ import annotations

import json
from pathlib import Path

from neon.tunnel import (
    MARK_BEGIN,
    MARK_END,
    TunnelConfig,
    build_ssh_stanza,
    disable_update_check,
    enable_tunnel,
    plan_tunnel,
    render_keep_tunnel,
    write_keep_tunnel,
    write_ssh_config,
)


def test_tunnel_is_disabled_unless_explicitly_enabled(tmp_path):
    config = TunnelConfig(session="qwen4-cascade")
    assert config.enabled is False
    assert plan_tunnel(config) is None
    assert write_ssh_config(tmp_path / "config", config) is None
    assert write_keep_tunnel(tmp_path / "keep.sh", config) is None
    assert not (tmp_path / "config").exists()
    assert not (tmp_path / "keep.sh").exists()


def test_stanza_has_the_verified_lines():
    config = TunnelConfig(
        session="s-42",
        colab="/usr/local/bin/colab",
        enabled=True,
        port=8000,
    )
    stanza = build_ssh_stanza(config)
    lines = stanza.splitlines()
    assert lines[0] == "Host colab-qwen4"
    assert "    HostName 127.0.0.1" in lines
    assert "    ProxyCommand /usr/local/bin/colab ssh --proxy-mode -s s-42" in lines
    assert "    ServerAliveInterval 30" in lines
    assert "    ServerAliveCountMax 3" in lines
    assert "    ExitOnForwardFailure yes" in lines
    assert "    LocalForward 8000 127.0.0.1:8000" in lines


def test_ssh_config_is_idempotent_and_preserves_foreign_hosts(tmp_path):
    path = tmp_path / "ssh" / "config"
    path.parent.mkdir()
    path.write_text("Host other\n    HostName example.org\n", encoding="utf-8")

    config = TunnelConfig(session="qwen4-cascade", colab="/usr/bin/colab", enabled=True)
    first = write_ssh_config(path, config)
    second = write_ssh_config(path, config)

    assert first == second
    text = path.read_text(encoding="utf-8")
    assert text.count("Host colab-qwen4") == 1
    assert "Host other" in text and "example.org" in text
    assert text.count(MARK_BEGIN) == 1 and text.count(MARK_END) == 1
    assert "ExitOnForwardFailure yes" in text

    # A different session updates its own block without duplicating it.
    write_ssh_config(path, TunnelConfig(session="new-session", colab="/usr/bin/colab", enabled=True))
    updated = path.read_text(encoding="utf-8")
    assert updated.count("Host colab-qwen4") == 1
    assert "new-session" in updated
    assert "Host other" in updated


def test_keep_tunnel_has_health_gate_backoff_and_timestamp_and_is_not_executed(tmp_path):
    script = render_keep_tunnel(
        TunnelConfig(session="qwen4-cascade", colab="/usr/bin/colab", enabled=True)
    )
    assert "while true" in script
    assert "curl -sf http://127.0.0.1:8000/v1/models" in script
    assert "date -u" in script
    assert "BACKOFF" in script and "MAX_BACKOFF" in script
    assert "ExitOnForwardFailure=yes" in script
    assert "ssh -N" in script

    out = tmp_path / "keep_tunnel.sh"
    written = write_keep_tunnel(out, TunnelConfig(session="qwen4-cascade", enabled=True))
    assert written == script
    assert out.exists()
    assert "keep_tunnel" not in str(out.read_text(encoding="utf-8"))  # no self-exec


def test_plan_only_when_enabled():
    plan = plan_tunnel(
        TunnelConfig(session="qwen4-cascade", colab="/usr/bin/colab", enabled=True)
    )
    assert plan is not None
    assert "Host colab-qwen4" in plan.ssh_stanza
    assert plan.to_dict()["enabled"] is True
    assert Path("/usr/bin/colab").is_absolute()


def test_settings_patch_preserves_unrelated_keys_and_is_idempotent(tmp_path):
    settings = tmp_path / "colab-cli" / "settings.json"
    settings.parent.mkdir()
    settings.write_text(
        '{"enable_update_check": true, "token_source": "env", "nested": {"keep": 1}}\n',
        encoding="utf-8",
    )
    first = disable_update_check(settings)
    assert first["enable_update_check"] is False
    assert first["token_source"] == "env"
    assert first["nested"] == {"keep": 1}
    text_after_first = settings.read_text(encoding="utf-8")
    second = disable_update_check(settings)
    assert second == first
    assert settings.read_text(encoding="utf-8") == text_after_first


def test_enable_tunnel_is_off_unless_explicitly_enabled(tmp_path):
    config = TunnelConfig(session="qwen4-cascade")
    settings = tmp_path / "settings.json"
    assert (
        enable_tunnel(
            config,
            enable_tunnel=False,
            settings_path=settings,
            ssh_config_path=tmp_path / "config",
            keep_tunnel_path=tmp_path / "keep.sh",
        )
        is None
    )
    assert not settings.exists()
    assert not (tmp_path / "config").exists()


def test_enable_tunnel_patches_banner_before_artifacts(tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text('{"enable_update_check": true, "keep": "me"}\n', encoding="utf-8")
    config = TunnelConfig(session="qwen4-cascade", colab="/usr/bin/colab", enabled=True)
    plan = enable_tunnel(
        config,
        settings_path=settings,
        ssh_config_path=tmp_path / "ssh" / "config",
        keep_tunnel_path=tmp_path / "keep.sh",
    )
    assert plan is not None
    payload = json.loads(settings.read_text(encoding="utf-8"))
    assert payload["enable_update_check"] is False
    assert payload["keep"] == "me"
    assert (tmp_path / "ssh" / "config").exists()
    assert (tmp_path / "keep.sh").exists()
