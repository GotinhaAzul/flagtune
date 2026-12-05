from __future__ import annotations

import os

import pytest

from flagtune import cli, local
from flagtune.hardware import Hardware

from helpers import FAKE_BENCH, llama_gguf


def sparse(path, size=60 * 1024 ** 2):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.truncate(size)
    return path


def test_file_path_is_returned_untouched(tmp_path):
    p = sparse(tmp_path / "model.gguf", 100)
    assert local.resolve_model_path(p) == str(p)


def test_folder_picks_the_main_file_over_mmproj_and_mtp(tmp_path):
    main = sparse(tmp_path / "model-Q4_K_M.gguf")
    sparse(tmp_path / "mmproj-F16.gguf", 1000)
    sparse(tmp_path / "model-Q4_K_M-mtp.gguf", 1000)
    assert local.resolve_model_path(tmp_path) == str(main)


def test_split_model_resolves_to_the_first_shard(tmp_path):
    first = sparse(tmp_path / "model-Q4_K_M-00001-of-00002.gguf")
    sparse(tmp_path / "model-Q4_K_M-00002-of-00002.gguf")
    assert local.resolve_model_path(tmp_path) == str(first)


def test_two_real_models_are_ambiguous(tmp_path):
    sparse(tmp_path / "a-Q4_K_M.gguf")
    sparse(tmp_path / "b-Q4_K_M.gguf")
    with pytest.raises(local.WeightsError, match="more than one model"):
        local.resolve_model_path(tmp_path)


def test_empty_folder_is_an_error(tmp_path):
    with pytest.raises(local.WeightsError, match="no .gguf"):
        local.resolve_model_path(tmp_path)


def test_local_command_resolves_a_folder_and_dry_runs(tmp_path, monkeypatch, capsys):
    weights = tmp_path / "weights"
    weights.mkdir()
    model = llama_gguf(weights / "model-Q4_K_M.gguf", layers=24)
    bench = tmp_path / "llama-bench"
    bench.write_text(FAKE_BENCH)
    bench.chmod(0o755)
    cpu = Hardware(backend="cpu", cpu_physical=4, cpu_logical=8,
                   ram_total_mib=32768, vram_total_mib=0)
    monkeypatch.setattr(cli, "detect", lambda vram=0: cpu)
    rc = cli.main([
        "local", str(weights), "--llama-bin", str(tmp_path), "--dry-run",
    ])
    out = capsys.readouterr().out
    assert rc == 0
    assert model.name in out
    assert "dry run: nothing was loaded" in out
