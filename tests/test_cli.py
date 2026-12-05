from __future__ import annotations

import json
import os
import stat

import pytest

from flagtune import cli
from flagtune.hardware import Hardware

from helpers import FAKE_BENCH, llama_gguf

pytestmark = pytest.mark.skipif(os.name == "nt", reason="fake binary uses a shebang")


@pytest.fixture
def fake_bin(tmp_path):
    path = tmp_path / "llama-bench"
    path.write_text(FAKE_BENCH)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


@pytest.fixture
def cpu(monkeypatch):
    monkeypatch.setattr(
        cli,
        "detect",
        lambda vram=0: Hardware(
            cpu_physical=4,
            cpu_logical=8,
            ram_total_mib=16384,
            ram_available_mib=12000,
            backend="cpu",
        ),
    )


def model(tmp_path):
    return llama_gguf(tmp_path / "m.gguf", layers=8, ctx=32768)


def test_tune_end_to_end_with_fake_engine(tmp_path, fake_bin, cpu, capsys):
    rc = cli.main([
        "tune", str(model(tmp_path)), "--llama-bin", str(tmp_path),
        "--preset", "fastest", "--max-seconds", "20", "--no-validate",
    ])
    out = capsys.readouterr().out
    assert rc == 0
    assert "best" in out
    assert "llama-server" in out
    assert "screened" in out


def test_json_profile_has_command_and_flags(tmp_path, fake_bin, cpu, capsys):
    out_json = tmp_path / "profile.json"
    rc = cli.main([
        "tune", str(model(tmp_path)), "--llama-bin", str(tmp_path),
        "--preset", "balanced", "--max-seconds", "20", "--no-validate",
        "--json", str(out_json),
    ])
    assert rc == 0
    data = json.loads(out_json.read_text())
    assert data["tool"] == "flagtune"
    assert data["result"]["command"][0] == "llama-server"
    assert data["result"]["flags"]["ctk"] == "q8_0"
    assert data["result"]["decode_tok_s"] > 0


def test_dry_run_loads_nothing(tmp_path, fake_bin, cpu, capsys):
    rc = cli.main([
        "tune", str(model(tmp_path)), "--llama-bin", str(tmp_path), "--dry-run",
    ])
    out = capsys.readouterr().out
    assert rc == 0
    assert "dry run: nothing was loaded" in out
    assert "planned candidate" in out


def test_dry_run_shows_engine_extras_and_overrides(tmp_path, fake_bin, cpu, capsys):
    m = llama_gguf(tmp_path / "moe.gguf", layers=24, moe=True)
    rc = cli.main([
        "tune", str(m), "--llama-bin", str(tmp_path), "--dry-run",
        "--no-op-offload", "--override-tensor", "blk\\.0=CPU",
        "--ncmoe-list", "0,18", "--ubatch-list", "128,256", "--threads", "4",
    ])
    out = capsys.readouterr().out
    assert rc == 0
    assert "-nopo 1" in out
    assert "-ot blk\\.0=CPU" in out
    assert "-ncmoe 18" in out
    assert "-ub 256" in out
    assert "-t 4" in out


def test_info_shows_kv_arithmetic(tmp_path, cpu, capsys):
    rc = cli.main(["info", str(model(tmp_path))])
    out = capsys.readouterr().out
    assert rc == 0
    assert "KV cache per token" in out
    assert "q8_0" in out
