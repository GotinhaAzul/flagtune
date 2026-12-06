"""Bring your own model, take it out, and the harness snippets."""

from __future__ import annotations

import io
import json
import os
import tarfile
from pathlib import Path

import pytest

from flagtune import cli, library
from helpers import llama_gguf


def _gguf(path: Path, size: int = 4096, **kw) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    llama_gguf(str(path), size_bytes=size, **kw)
    return path


def _split(folder: Path, stem: str = "big-Q4_K_M") -> Path:
    first = _gguf(folder / ("%s-00001-of-00002.gguf" % stem))
    (folder / ("%s-00002-of-00002.gguf" % stem)).write_bytes(b"\0" * 2048)
    (folder / "mmproj-big-F16.gguf").write_bytes(b"\0" * 512)
    return first


def test_guess_quant_and_names():
    assert library.guess_quant("Qwen3-8B-Q4_K_M.gguf") == "Q4_K_M"
    assert library.guess_quant("model-IQ2_XXS-00001-of-00003.gguf") == "IQ2_XXS"
    assert library.guess_quant("gemma-3-12b-it-BF16.gguf") == "BF16"
    assert library.guess_quant("plain.gguf") == ""
    assert library.model_stem("a-Q8_0-00002-of-00004.gguf") == "a-Q8_0"
    assert library.pretty_name("Qwen3-8B-Q4_K_M") == "Qwen3-8B"


def test_link_registers_every_shard_and_the_mmproj_without_copying(tmp_path):
    src = tmp_path / "weights"
    first = _split(src)
    root = tmp_path / "models"
    entry = library.register_local(root, str(src))
    assert entry["linked"] and entry["complete"] and entry["custom"]
    assert entry["model_path"] == str(first.resolve())
    assert entry["mmproj"].endswith("mmproj-big-F16.gguf")
    assert len(entry["paths"]) == 3
    assert entry["quant"] == "Q4_K_M" and entry["context"] == 32768
    assert sorted(p.name for p in (root / entry["id"]).iterdir()) == ["model.json"]  # nothing copied
    with pytest.raises(library.LibraryError, match="already"):
        library.register_local(root, str(first))

    result = library.remove(root, entry["id"])
    assert result["linked"] and len(result["kept"]) == 3
    assert first.is_file() and not (root / entry["id"]).exists()  # forgotten, not deleted


def test_incomplete_split_is_refused(tmp_path):
    first = _gguf(tmp_path / "w" / "x-00001-of-00003.gguf")
    (tmp_path / "w" / "x-00002-of-00003.gguf").write_bytes(b"\0")
    with pytest.raises(library.LibraryError, match="incomplete"):
        library.register_local(tmp_path / "models", str(first))


def test_copy_in_leaves_the_source_and_owns_the_copy(tmp_path):
    src = _gguf(tmp_path / "in" / "Tiny-Q8_0.gguf", size=200_000)
    seen = []
    entry = library.copy_in(tmp_path / "models", str(src), "My Tiny", lambda d, t, n: seen.append(d))
    assert entry["id"] == "my-tiny" and entry["name"] == "My Tiny"
    assert not entry["linked"] and entry["complete"]
    assert Path(entry["model_path"]).parent == tmp_path / "models" / "my-tiny"
    assert src.is_file() and seen and seen[-1] == src.stat().st_size


def test_custom_fit_reads_the_header(tmp_path):
    small = _gguf(tmp_path / "s.gguf", size=500 * 1024 * 1024)
    fit = library.custom_fit(str(small), vram_mib=16000, ram_mib=32000, unified=False)
    assert fit["grade"] == "ok" and fit["status"] == "full" and fit["native_ctx"] == 32768
    assert library.custom_fit(str(tmp_path / "missing.gguf"), 16000, 32000, False) is None


def test_scan_groups_shards_and_marks_registered(tmp_path):
    root = tmp_path / "scan"
    big = root / "lmstudio" / "org" / "model-Q4_K_M.gguf"
    big.parent.mkdir(parents=True)
    with open(big, "wb") as f:
        f.truncate(60 * 1024 * 1024)  # sparse: big enough to count as a model
    hf = root / "hub" / "models--org--name" / "snapshots" / "abc" / "n-Q8_0-00001-of-00002.gguf"
    hf.parent.mkdir(parents=True)
    for i in (1, 2):
        with open(hf.with_name("n-Q8_0-%05d-of-00002.gguf" % i), "wb") as f:
            f.truncate(40 * 1024 * 1024)
    (root / "tiny.gguf").write_bytes(b"\0" * 10)  # too small to be a model
    models = tmp_path / "models"
    found = library.scan([root], models)
    assert {r["file"] for r in found} == {"model-Q4_K_M.gguf", "n-Q8_0-00001-of-00002.gguf"}
    split = next(r for r in found if r["shards"] == 2)
    assert split["label"] == "org/name" and split["quant"] == "Q8_0"
    library.register_local(models, str(big))
    again = {r["file"]: r for r in library.scan([root], models)}
    assert again["model-Q4_K_M.gguf"]["registered"] is True


def test_hf_groups_pick_quants_and_flag_mmproj():
    tree = [
        {"path": "x-Q4_K_M.gguf", "size": 5},
        {"path": "Q8_0/x-Q8_0-00001-of-00002.gguf", "size": 7},
        {"path": "Q8_0/x-Q8_0-00002-of-00002.gguf", "size": 7},
        {"path": "mmproj-F16.gguf", "size": 1},
        {"path": "README.md", "size": 1},
    ]
    data = library.hf_groups(tree)
    assert [(g["quant"], g["size"], g["complete"]) for g in data["groups"]] == [("Q4_K_M", 5, True), ("Q8_0", 14, True)]
    assert data["mmproj"] == [{"path": "mmproj-F16.gguf", "size": 1}]


def _tuned(root: Path, src: Path) -> dict:
    entry = library.register_local(root, str(src))
    Path(entry["dir"], "profile.json").write_text(json.dumps({
        "preset": {"name": "balanced"},
        "result": {"context": 65536, "decode_tok_s": 42.5, "prefill_tok_s": 900,
                   "command": ["llama-server", "-m", entry["model_path"], "-c", "65536", "-ngl", "99",
                               "-ub", "512", "-fa", "on", "--port", "9"]}}))
    return library.find(root, entry["id"])


def test_launch_formats_carry_the_tuned_flags(tmp_path):
    src = tmp_path / "w"
    _split(src)
    entry = _tuned(tmp_path / "models", src)
    assert entry["preset"] == "balanced"
    cmd = library.shell_command(entry, "/opt/llama-server")
    assert cmd.startswith("/opt/llama-server -m ") and "-c 65536 -ngl 99 -ub 512 -fa on" in cmd
    assert "--mmproj" in cmd and "--port 8080" in cmd and "--port 9" not in cmd
    script = library.run_script(entry, bundle=True)
    assert script.startswith("#!/bin/sh") and '-m "$DIR/big-Q4_K_M-00001-of-00002.gguf"' in script
    assert "42.5 tok/s" in script and '"$@"' in script
    mf = library.modelfile(entry, bundle=True)
    assert "PARAMETER num_ctx 65536" in mf and "PARAMETER num_gpu 99" in mf and "merge" in mf
    assert '"%s":' % entry["id"] in library.llama_swap(entry)


def test_export_copy_and_move(tmp_path):
    root = tmp_path / "models"
    owned = library.copy_in(root, str(_gguf(tmp_path / "in" / "Own-Q4_0.gguf", size=10_000)))
    Path(owned["dir"], "profile.json").write_text(json.dumps({"result": {"command": ["llama-server", "-c", "4096"]}}))
    owned = library.find(root, owned["id"])

    out = library.export_bundle(owned, tmp_path / "out", models_dir=root)
    assert sorted(p.name for p in out.iterdir()) == ["Modelfile", "Own-Q4_0.gguf", "README.txt", "model.json",
                                                    "profile.json", "run.sh"]
    assert os.access(out / "run.sh", os.X_OK)
    assert json.loads((out / "model.json").read_text())["files"][0]["path"] == "Own-Q4_0.gguf"
    assert library.find(root, owned["id"]) is not None  # a copy leaves the library alone
    with pytest.raises(library.LibraryError, match="not empty"):
        library.export_bundle(owned, tmp_path / "out", models_dir=root)

    moved = library.export_bundle(owned, tmp_path / "moved", move=True, models_dir=root)
    assert (moved / "Own-Q4_0.gguf").is_file()
    assert library.find(root, owned["id"]) is None  # moved out: no longer in the library

    linked_src = _gguf(tmp_path / "keep" / "Linked-Q8_0.gguf")
    linked = library.register_local(root, str(linked_src))
    library.export_bundle(linked, tmp_path / "out2", move=True, models_dir=root)
    assert linked_src.is_file() and library.find(root, linked["id"]) is not None  # never taken away


def test_tar_stream_has_weights_and_launchers(tmp_path):
    root = tmp_path / "models"
    entry = library.register_local(root, str(_gguf(tmp_path / "w" / "T-Q4_K_M.gguf")))
    buf = io.BytesIO()
    library.stream_tar(entry, buf)
    buf.seek(0)
    with tarfile.open(fileobj=buf) as tar:
        names = sorted(tar.getnames())
        assert names == sorted("%s/%s" % (entry["id"], n) for n in
                               ("T-Q4_K_M.gguf", "run.sh", "Modelfile", "README.txt", "model.json"))
        assert tar.getmember("%s/run.sh" % entry["id"]).mode == 0o755


def test_connect_snippets():
    snips = {s["id"]: s for s in library.connect_snippets("http://box:8090", [{"id": "qwen", "name": "Qwen"}])}
    assert "OPENAI_BASE_URL=http://box:8090/v1" in snips["env"]["text"]
    assert "OPENAI_MODEL=qwen" in snips["env"]["text"]
    oc = json.loads(snips["opencode"]["text"])
    assert oc["provider"]["flagtune"]["options"]["baseURL"] == "http://box:8090/v1"
    assert "qwen" in oc["provider"]["flagtune"]["models"]
    keyed = {s["id"]: s for s in library.connect_snippets("http://box:8090/v1", [], key_required=True)}
    assert "$FLAGTUNE_API_KEY" in keyed["curl"]["text"] and "MODEL_ID" in keyed["curl"]["text"]


def test_cli_import_list_export_remove(tmp_path, capsys):
    src = _gguf(tmp_path / "w" / "Cli-Q4_K_M.gguf")
    root = tmp_path / "models"
    assert cli.main(["import", str(src), "--dir", str(root)]) == 0
    assert "linked" in capsys.readouterr().out
    assert cli.main(["list", "--dir", str(root)]) == 0
    out = capsys.readouterr().out
    assert "cli-q4_k_m" in out and "linked" in out and "untuned" in out
    assert cli.main(["export", "cli-q4_k_m", "--print", "command", "--dir", str(root)]) == 0
    assert "-m %s" % src.resolve() in capsys.readouterr().out
    assert cli.main(["export", "cli-q4_k_m", str(tmp_path / "out"), "--dir", str(root)]) == 0
    assert (tmp_path / "out" / "cli-q4_k_m" / "run.sh").is_file()
    assert cli.main(["remove", "cli-q4_k_m", "--yes", "--dir", str(root)]) == 0
    assert src.is_file() and library.installed_models(root) == []


def test_cli_connect_falls_back_to_the_library(tmp_path, capsys):
    root = tmp_path / "models"
    library.register_local(root, str(_gguf(tmp_path / "w" / "Con-Q4_K_M.gguf")))
    assert cli.main(["connect", "--url", "http://127.0.0.1:9", "--format", "env", "--dir", str(root)]) == 0
    out = capsys.readouterr().out
    assert "OPENAI_BASE_URL=http://127.0.0.1:9/v1" in out and "OPENAI_MODEL=con-q4_k_m" in out


def test_serve_dry_run_accepts_a_library_id(tmp_path, capsys):
    root = tmp_path / "models"
    src = tmp_path / "w"
    _split(src)
    entry = _tuned(root, src)
    fake = tmp_path / "llama-server"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    assert cli.main(["serve", entry["id"], "--dir", str(root), "--dry-run", "--llama-bin", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "-c 65536" in out and "--alias %s" % entry["id"] in out and "--mmproj" in out
