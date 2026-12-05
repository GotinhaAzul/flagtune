from __future__ import annotations

import json
import os
import stat

import pytest

from flagtune import cli
from flagtune.hardware import Hardware
from flagtune.placement import PlacementRow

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


def test_placement_probe_drives_the_candidate_set(tmp_path, fake_bin, monkeypatch, capsys):
    m = llama_gguf(tmp_path / "moe.gguf", layers=24, moe=True)
    monkeypatch.setattr(
        cli, "detect",
        lambda vram=0, disk_path="": Hardware(
            gpu_name="RTX", vram_total_mib=16384, vram_free_mib=15516,
            backend="cuda", gpu_vendor="nvidia", gpu_count=1,
            cpu_physical=4, cpu_logical=8, ram_total_mib=32768,
        ),
    )
    monkeypatch.setattr(cli.placement, "needs_probe", lambda *_: True)
    seen = {}

    def fake_frontier(*args, **kwargs):
        seen.update(kwargs)
        return [PlacementRow(ncmoe=18, ubatch=2048, ok=True,
                             vram_free_mib=968, load_s=1.0)]

    monkeypatch.setattr(cli.placement, "find_frontier", fake_frontier)
    rc = cli.main([
        "tune", str(m), "--llama-bin", str(tmp_path),
        "--preset", "balanced", "--max-seconds", "60", "--max-probes", "5",
    ])
    out = capsys.readouterr().out
    assert rc == 0
    assert seen["max_probes"] == 5
    assert "placement (load probe at" in out
    assert "ncmoe=18" in out
    assert "context validated by placement probe" in out


def test_info_shows_kv_arithmetic(tmp_path, cpu, capsys):
    rc = cli.main(["info", str(model(tmp_path))])
    out = capsys.readouterr().out
    assert rc == 0
    assert "KV cache per token" in out

    assert "q8_0" in out


def test_models_json_fits_without_loading(capsys):
    rc = cli.main(["models", "--vram-mib", "16384", "--ram-mib", "32768", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload["fits"]
    assert all(f["status"] in {"full", "partial", "cpu"} for f in payload["fits"])


def test_models_matrix_prints_every_class(capsys):
    rc = cli.main(["models", "--matrix"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "8 GB / 16 GB RAM" in out
    assert "Apple 64 GB unified" in out
    assert "CPU only / 32 GB" in out


def test_pick_returns_exactly_one_model(capsys):
    rc = cli.main(["pick", "--vram-mib", "16384", "--ram-mib", "32768", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload["tier"]["rung"]["ram_gb"] == 32
    assert payload["one"]["id"] == "qwen4-35b-a3b"


def test_tiers_cli_prints_the_ladder(capsys):
    rc = cli.main(["tiers"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "RAM only" in out and "RAM + VRAM" in out
    assert "16+32" in out
