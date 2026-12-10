"""Opt-in SSH tunnel artefacts — **OFF BY DEFAULT**.

Colab's FAQ only permits SSH when the compute-unit balance is positive; the
free tier bans SSH shells.  This project's primary transports are
``colab exec`` and the ``colab url`` browser attach, so the tunnel is
deliberately not part of any default code path.  Nothing here opens a socket:
this module only renders an ``~/.ssh/config`` stanza and a supervisor shell
script that the user may choose to run.

``write_ssh_config`` is idempotent: its own marked block is replaced, and
foreign hosts are preserved byte-for-byte.  ``write_keep_tunnel`` emits the
supervisor but never executes it.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

HOST_ALIAS = "colab-qwen4"
DEFAULT_SETTINGS = Path.home() / ".config" / "colab-cli" / "settings.json"
REMOTE_HOST = "127.0.0.1"
DEFAULT_PORT = 8000

MARK_BEGIN = f"# >>> colab-neon tunnel: {HOST_ALIAS} (managed) >>>"
MARK_END = f"# <<< colab-neon tunnel: {HOST_ALIAS} <<<"


class TunnelError(RuntimeError):
    """The tunnel is disabled or its artefacts could not be produced."""


@dataclass(frozen=True)
class TunnelConfig:
    """Inputs for a tunnel plan.  ``enabled=False`` is the default and wins."""

    session: str = "qwen4-cascade"
    colab: str = ""  # absolute path resolved from $PATH when empty
    enabled: bool = False
    port: int = DEFAULT_PORT
    host_alias: str = HOST_ALIAS
    remote_host: str = REMOTE_HOST
    ssh_config_path: Optional[str] = None
    keep_tunnel_path: Optional[str] = None


@dataclass
class TunnelPlan:
    """Rendered, not executed: exactly what the user would opt into."""

    ssh_stanza: str
    keep_tunnel_script: str
    config: TunnelConfig

    def to_dict(self) -> dict:
        return {
            "enabled": True,
            "host_alias": self.config.host_alias,
            "session": self.config.session,
            "port": self.config.port,
            "ssh_stanza": self.ssh_stanza,
            "keep_tunnel_script": self.keep_tunnel_script,
        }


def resolve_colab(path: Optional[str] = None) -> str:
    """Absolute CLI path, regardless of whether it is currently installed."""
    if path:
        return os.path.abspath(os.path.expanduser(path))
    found = shutil.which("colab") or shutil.which("colab-cli")
    return os.path.abspath(found) if found else "colab"


def build_ssh_stanza(config: TunnelConfig) -> str:
    """The managed ``Host`` block, without the marker lines."""
    alias = config.host_alias or HOST_ALIAS
    colab = resolve_colab(config.colab)
    proxy = f"{shlex.quote(colab)} ssh --proxy-mode -s {shlex.quote(config.session)}"
    port = int(config.port)
    remote = config.remote_host or REMOTE_HOST
    return "\n".join(
        [
            f"Host {alias}",
            f"    HostName {REMOTE_HOST}",
            f"    ProxyCommand {proxy}",
            "    ServerAliveInterval 30",
            "    ServerAliveCountMax 3",
            "    ExitOnForwardFailure yes",
            f"    LocalForward {port} {remote}:{port}",
        ]
    )


def require_enabled(config: TunnelConfig) -> None:
    if not config.enabled:
        raise TunnelError(
            "SSH tunnel is OFF by default; pass enabled=True only when your "
            "Colab compute-unit balance is positive (free tier bans SSH shells)"
        )


def disable_update_check(path: Path | str = DEFAULT_SETTINGS) -> dict:
    """Set ``enable_update_check=false`` surgically, preserving other keys.

    The CLI's ``[colab] A new version …`` banner is printed to stdout and
    corrupts the ``ProxyCommand`` binary stream, so this must happen before an
    SSH tunnel is ever opened.  Atomic and idempotent.
    """
    target = Path(path).expanduser()
    existing: dict = {}
    if target.exists():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise TunnelError(
                f"refusing to rewrite invalid JSON at {target}: {exc}"
            ) from exc
        if not isinstance(existing, dict):
            raise TunnelError(f"refusing to rewrite non-object JSON at {target}")
    updated = dict(existing)
    updated["enable_update_check"] = False
    if existing == updated and target.exists():
        return updated
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".colab-neon.tmp")
    tmp.write_text(
        json.dumps(updated, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(target)
    return updated


def enable_tunnel(
    config: TunnelConfig,
    *,
    enable_tunnel: Optional[bool] = None,
    ssh_config_path: Optional[Path | str] = None,
    keep_tunnel_path: Optional[Path | str] = None,
    settings_path: Optional[Path | str] = None,
    dry_run: bool = False,
) -> Optional[TunnelPlan]:
    """The only sanctioned opt-in path: patch banner, then render artefacts.

    ``enable_tunnel=False`` (or the default ``config.enabled=False``) makes
    this a no-op returning ``None``.  Nothing is executed; the supervisor
    script is left on disk for the user to run.
    """
    opted_in = config.enabled if enable_tunnel is None else bool(enable_tunnel)
    if not opted_in:
        return None
    require_enabled(config)
    disable_update_check(settings_path or DEFAULT_SETTINGS)
    plan = plan_tunnel(config)
    if plan is None:
        return None
    if not dry_run:
        destination = ssh_config_path or config.ssh_config_path or (Path.home() / ".ssh" / "config")
        write_ssh_config(destination, config)
        supervisor = keep_tunnel_path or config.keep_tunnel_path or (Path.home() / ".colab-neon" / "keep_tunnel.sh")
        write_keep_tunnel(supervisor, config)
    return plan



def plan_tunnel(config: TunnelConfig) -> Optional[TunnelPlan]:
    """Return the plan only when explicitly enabled; otherwise ``None``."""
    if not config.enabled:
        return None
    require_enabled(config)
    return TunnelPlan(
        ssh_stanza=build_ssh_stanza(config),
        keep_tunnel_script=render_keep_tunnel(config),
        config=config,
    )


def _managed_block(stanza: str) -> str:
    return f"{MARK_BEGIN}\n{stanza}\n{MARK_END}"


def write_ssh_config(
    path: Path | str, config: TunnelConfig, *, dry_run: bool = False
) -> Optional[str]:
    """Idempotently upsert only our marked stanza.  Returns the whole file text."""
    if not config.enabled:
        return None
    target = Path(path).expanduser()
    existing = target.read_text(encoding="utf-8") if target.exists() else ""
    block = _managed_block(build_ssh_stanza(config))

    if MARK_BEGIN in existing and MARK_END in existing:
        before, rest = existing.split(MARK_BEGIN, 1)
        _old, after = rest.split(MARK_END, 1)
        prefix = before.rstrip("\n")
        suffix = after.lstrip("\n")
        parts = [part for part in (prefix, block, suffix) if part]
        text = "\n\n".join(parts).rstrip("\n") + "\n"
    elif existing.strip():
        text = existing.rstrip("\n") + "\n\n" + block + "\n"
    else:
        text = block + "\n"

    if dry_run:
        return text
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".colab-neon.tmp")
    tmp.write_text(text, encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(target)
    return text


def render_keep_tunnel(config: TunnelConfig) -> str:
    """Supervisor with a health gate, timestamped log and capped backoff."""
    port = int(config.port)
    alias = config.host_alias or HOST_ALIAS
    health_url = f"http://{REMOTE_HOST}:{port}/v1/models"
    config_path = config.ssh_config_path or str(Path.home() / ".ssh" / "config")
    log_path = str(Path.home() / ".colab-neon" / "tunnel.log")
    return f"""#!/usr/bin/env bash
# Generated by neon.tunnel.  OPT-IN ONLY: review Colab's SSH policy first.
# Supervisor: reconnect loop, health gate, timestamped log, capped backoff.
set -uo pipefail

HOST_ALIAS="{alias}"
HEALTH_URL="{health_url}"
SSH_CONFIG="{config_path}"
LOG="{log_path}"
MAX_BACKOFF=300
BACKOFF=2

mkdir -p "$(dirname "$LOG")"
log() {{ printf '[%s] %s\\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "$LOG"; }}

log "supervisor start alias=$HOST_ALIAS health=$HEALTH_URL"
while true; do
    log "connecting $HOST_ALIAS"
    ssh -N -F "$SSH_CONFIG" -o ExitOnForwardFailure=yes "$HOST_ALIAS" &
    SSH_PID=$!

    for _ in $(seq 1 60); do
        if curl -sf {health_url} >/dev/null 2>&1; then
            break
        fi
        sleep 2
    done

    if curl -sf {health_url} >/dev/null 2>&1; then
        log "healthy: /v1/models answered"
        BACKOFF=2
        wait "$SSH_PID"
        log "ssh exited (rc=$?); reconnecting"
    else
        log "health gate failed: no answer from /v1/models"
        kill "$SSH_PID" 2>/dev/null || true
        wait "$SSH_PID" 2>/dev/null || true
    fi

    log "backoff ${{BACKOFF}}s"
    sleep "$BACKOFF"
    BACKOFF=$(( BACKOFF * 2 ))
    if [ "$BACKOFF" -gt "$MAX_BACKOFF" ]; then
        BACKOFF=$MAX_BACKOFF
    fi
done
"""


def write_keep_tunnel(
    path: Path | str, config: TunnelConfig, *, dry_run: bool = False
) -> Optional[str]:
    """Write the supervisor script (never runs it); ``None`` when disabled."""
    if not config.enabled:
        return None
    target = Path(path).expanduser()
    script = render_keep_tunnel(config)
    if dry_run:
        return script
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".colab-neon.tmp")
    tmp.write_text(script, encoding="utf-8")
    os.chmod(tmp, 0o755)
    tmp.replace(target)
    return script
