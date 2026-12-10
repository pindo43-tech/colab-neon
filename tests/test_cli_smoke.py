"""End-to-end CLI smoke tests, all runnable with zero GPU/network."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

from neon.jobs import JobRunner


def run_cli(home: Path, *args: str, timeout: int = 240) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["NEON_HOME"] = str(home)
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, "-m", "neon", *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )


def test_plan_json_on_cpu_only_machine(tmp_path):
    proc = run_cli(tmp_path, "plan", "--json")
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["backend"] in {"cpu-llama", "cuda-llama"}
    assert plan["quant"] in {"Q6_K_XL", "Q5_K_M", "Q4_K_XL", "Q4_K_M", "Q3_K_XL", "Q3_XXS"}
    assert plan["reason"]
    assert plan["files"]
    assert plan["ctx"] >= 512


def test_status_json_never_crashes(tmp_path):
    proc = run_cli(tmp_path, "status", "--json")
    assert proc.returncode == 0, proc.stderr
    status = json.loads(proc.stdout)
    assert status["hardware"]["kind"] in {"cuda", "tpu", "cpu"}
    assert status["home"] == str(tmp_path)
    assert "models" in status and "server" in status


def test_help_for_import_and_export(tmp_path):
    for command in ("import", "export"):
        proc = run_cli(tmp_path, command, "--help")
        assert proc.returncode == 0, proc.stderr
        assert command in proc.stdout


def test_chat_fails_clearly_when_server_is_down(tmp_path):
    proc = run_cli(tmp_path, "chat", "-p", "hi", "--port", "9")
    assert proc.returncode == 2
    assert "serve" in proc.stderr.lower()


def test_serve_requires_weights_before_downloading_binaries(tmp_path):
    proc = run_cli(tmp_path, "serve", "--port", "8099")
    assert proc.returncode == 2
    assert "pull" in proc.stderr.lower()


def test_ui_mock_renders_without_model(tmp_path):
    proc = run_cli(tmp_path, "ui", "--mock")
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["widget"] == "VBox"
    assert payload["children"] >= 8
    assert payload["mock"] is True


def test_pack_dry_run_is_resumable(tmp_path):
    out = tmp_path / "pics"
    proc = run_cli(tmp_path, "pack", "-n", "2", "--prompt", "a red square", "--out", str(out), "--json")
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["summary"]["done"] == 2
    files = sorted(out.glob("*.png"))
    assert [p.name for p in files] == ["01.png", "02.png"]
    for path in files:
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    again = run_cli(tmp_path, "pack", "-n", "2", "--prompt", "a red square", "--out", str(out), "--json")
    assert again.returncode == 0, again.stderr
    resumed = json.loads(again.stdout)
    assert resumed["summary"]["done"] == 0
    assert resumed["summary"]["pending"] == 0
    assert len(resumed["outputs"]) == 2


def test_export_import_roundtrip(tmp_path):
    home_a = tmp_path / "account-a"
    home_a.mkdir()
    runner = JobRunner(home_a, "demo")
    job = runner.add("unit", "stateful")
    runner.mark_done(job, {"answer": 42})
    (home_a / "config.json").write_text(json.dumps({"ctx": 4096}))

    bundle = tmp_path / "state.zip"
    exported = run_cli(home_a, "export", "--out", str(bundle), "--json")
    assert exported.returncode == 0, exported.stderr
    payload = json.loads(exported.stdout)
    assert Path(payload["out"]).exists()
    assert payload["files"] >= 3

    home_b = tmp_path / "account-b"
    imported = run_cli(home_b, "import", str(bundle), "--json")
    assert imported.returncode == 0, imported.stderr
    assert (home_b / "jobs" / "demo" / "markers" / f"{job.id}.done.json").exists()
    assert (home_b / "config.json").read_text() == json.dumps({"ctx": 4096})
    assert json.loads(imported.stdout)["merged"] >= 3

    # a second import without --force must not duplicate manifest lines
    again = run_cli(home_b, "import", str(bundle), "--json")
    assert again.returncode == 0, again.stderr
    assert json.loads(again.stdout)["skipped"] >= 1


def test_import_rejects_path_traversal(tmp_path):
    bundle = tmp_path / "evil.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("../evil.txt", "pwned")
        archive.writestr("jobs/demo/manifest.jsonl", '{"event":"job","id":"x"}\n')
    target = tmp_path / "safe-home"
    proc = run_cli(target, "import", str(bundle), "--json")
    assert proc.returncode == 0, proc.stderr
    assert not (target.parent / "evil.txt").exists()
    assert not (tmp_path / "evil.txt").exists()
    assert json.loads(proc.stdout)["skipped"] >= 1


def test_bench_reports_down_without_crashing(tmp_path):
    proc = run_cli(tmp_path, "bench", "--port", "9")
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["healthy"] is False
    assert "serve" in payload["hint"]


def test_export_help_and_import_help_are_exposed():
    proc = subprocess.run(
        [sys.executable, "-m", "neon", "export", "--help"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0
    assert "--with-models" in proc.stdout
