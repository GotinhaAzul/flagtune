from __future__ import annotations

import hashlib
import json

import pytest

from flagtune import cli, install

SHA = "a" * 64


def tree():
    return [
        {"path": "m-Q4_K_M-00001-of-00002.gguf", "size": 10, "lfs": {"oid": SHA}},
        {"path": "m-Q4_K_M-00002-of-00002.gguf", "size": 20, "lfs": {"oid": SHA}},
        {"path": "m-Q8_0.gguf", "size": 30, "lfs": {"oid": SHA}},
        {"path": "mtp-m-Q4_K_M.gguf", "size": 5},
        {"path": "mmproj-F16.gguf", "size": 40},
        {"path": "README.md", "size": 1},
    ]


def test_pick_files_selects_all_shards_and_skips_drafters():
    files = install.pick_files(tree(), quant="Q4_K_M")
    assert [f.path for f in files] == [
        "m-Q4_K_M-00001-of-00002.gguf",
        "m-Q4_K_M-00002-of-00002.gguf",
    ]
    assert files[0].sha256 == SHA
    assert files[0].size == 10


def test_pick_files_rejects_an_incomplete_shard_set():
    broken = [e for e in tree() if not e["path"].endswith("-00002-of-00002.gguf")]
    with pytest.raises(install.InstallError, match="incomplete shard"):
        install.pick_files(broken, quant="Q4_K_M")


def test_pick_files_can_add_the_vision_projector():
    files = install.pick_files(tree(), quant="Q4_K_M", vision=True)
    assert "mmproj-F16.gguf" in [f.path for f in files]


def test_pick_files_accepts_exact_paths():
    files = install.pick_files(tree(), files=["m-Q8_0.gguf"])
    assert [f.path for f in files] == ["m-Q8_0.gguf"]


def test_download_file_verifies_size_and_sha(tmp_path, monkeypatch):
    src = tmp_path / "repo"
    src.mkdir()
    payload = b"flagtune" * 1000
    (src / "blob.bin").write_bytes(payload)
    monkeypatch.setattr(install, "RESOLVE", "file://%s/%s")
    remote = install.RemoteFile("blob.bin", len(payload), hashlib.sha256(payload).hexdigest())
    out = install.download_file(str(src), remote, tmp_path / "dest" / "blob.bin")
    assert out.read_bytes() == payload


def test_download_file_rejects_a_bad_sha(tmp_path, monkeypatch):
    src = tmp_path / "repo"
    src.mkdir()
    (src / "blob.bin").write_bytes(b"data")
    monkeypatch.setattr(install, "RESOLVE", "file://%s/%s")
    remote = install.RemoteFile("blob.bin", 4, SHA)
    with pytest.raises(install.InstallError, match="sha256 mismatch"):
        install.download_file(str(src), remote, tmp_path / "blob.bin")


def test_install_dry_run_resolves_without_downloading(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.install_mod, "fetch_tree", lambda repo: tree())
    rc = cli.main([
        "install", "--model", "minicpm-ocr", "--quant", "Q8_0",
        "--dir", str(tmp_path), "--dry-run",
    ])
    out = capsys.readouterr().out
    assert rc == 0
    assert "MiniCPM-OCR" in out
    assert "dry run: nothing downloaded" in out
    assert not list(tmp_path.rglob("*.gguf"))


def test_install_downloads_the_selected_file_without_tuning(tmp_path, monkeypatch, capsys):
    src = tmp_path / "repo"
    src.mkdir()
    payload = b"tiny-model"
    (src / "m-Q8_0.gguf").write_bytes(payload)
    fake_tree = [{"path": "m-Q8_0.gguf", "size": len(payload)}]
    monkeypatch.setattr(cli.install_mod, "fetch_tree", lambda repo: fake_tree)
    monkeypatch.setattr(install, "RESOLVE", "file://%s/%s")
    rc = cli.main([
        "install", "--model", "minicpm-ocr", "--quant", "Q8_0",
        "--repo", str(src), "--file", "m-Q8_0.gguf",
        "--dir", str(tmp_path / "dest"), "--yes", "--no-tune",
    ])
    out = capsys.readouterr().out
    assert rc == 0
    assert "downloaded 1 file(s)" in out
    got = tmp_path / "dest" / "minicpm-ocr" / "m-Q8_0.gguf"
    assert got.read_bytes() == payload
    meta = json.loads((got.parent / "model.json").read_text())
    assert meta["model"] == "minicpm-ocr"
    assert meta["quant"] == "Q8_0"
