#!/usr/bin/env python3
"""Work's folder home: list files by kind, filter, and make new files in the folder."""
import argparse
from base64 import b64encode
from io import BytesIO
import json
import os
from pathlib import Path
from socket import socket
import subprocess
import tempfile

from openpyxl import Workbook, load_workbook
from playwright.sync_api import expect, sync_playwright

from work_pdf_smoke import OPFS, fixture, wait_for_server

LIST = """async () => { const root = await navigator.storage.getDirectory();
  const folder = await root.getDirectoryHandle('Documents'); const out = [];
  for await (const name of folder.keys()) out.push(name); return out.sort(); }"""
READ = """async name => { const root = await navigator.storage.getDirectory();
  const folder = await root.getDirectoryHandle('Documents');
  return Array.from(new Uint8Array(await (await (await folder.getFileHandle(name)).getFile()).arrayBuffer())); }"""


def book_bytes():
    book = Workbook()
    book.active.append(["Item", 3])
    out = BytesIO()
    book.save(out)
    return out.getvalue()


def smoke(binary):
    files = [["notes/report.pdf", fixture()], ["budget.xlsx", book_bytes()]]
    inputs = json.dumps([[name, b64encode(data).decode()] for name, data in files])
    with tempfile.TemporaryDirectory(prefix="flagtune-home-") as local:
        work = Path(local)
        with socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        env = os.environ | {"FLAGTUNE_STATE": str(work / "state"), "FLAGTUNE_MODELS": str(work / "models")}
        with (work / "flagtune.log").open("w+") as log:
            proc = subprocess.Popen([str(binary), "ui", "--port", str(port)], env=env, stdout=log, stderr=log)
            try:
                wait_for_server(base, proc)
                with sync_playwright() as pw:
                    browser = pw.chromium.launch(executable_path=os.environ.get("CHROMIUM_BIN"), args=["--no-sandbox"])
                    page = browser.new_page(accept_downloads=True)
                    errors = []
                    page.on("pageerror", lambda err: errors.append(str(err)))
                    page.add_init_script(f"({OPFS})({inputs})")
                    page.route("**/api/status", lambda route: route.fulfill(json={"ok": True, "model": "fixture", "context": 8192}))
                    page.goto(base + "/work")
                    page.get_by_role("button", name="Choose folder").click()
                    home = page.get_by_role("region", name="Folder home")
                    expect(home.get_by_role("heading", name="Documents")).to_be_visible()
                    expect(page.locator("#workspace-summary")).to_have_text("1 PDF · 1 workbook")
                    files_list = page.locator("#home-files")
                    expect(files_list.get_by_role("button")).to_have_count(2)
                    expect(files_list.get_by_role("button", name="report.pdf")).to_contain_text("notes")

                    home.get_by_role("button", name="New spreadsheet").click()
                    expect(page.locator("#notice")).to_have_text("Made Untitled spreadsheet.xlsx in Documents.")
                    assert page.evaluate(LIST) == ["Untitled spreadsheet.xlsx", "budget.xlsx", "notes"]
                    load_workbook(BytesIO(bytes(page.evaluate(READ, "Untitled spreadsheet.xlsx"))))
                    expect(page.get_by_role("textbox", name="Cell value or formula")).to_be_visible()
                    page.get_by_role("button", name="Folder home").click()
                    expect(files_list.get_by_role("button").first).to_contain_text("Untitled spreadsheet.xlsx")
                    expect(files_list.get_by_role("button").first).to_contain_text("open")
                    home.get_by_role("button", name="New spreadsheet").click()
                    expect(page.locator("#notice")).to_have_text("Made Untitled spreadsheet 2.xlsx in Documents.")
                    page.get_by_role("button", name="Folder home").click()
                    files_list.get_by_role("button", name="budget.xlsx").click()
                    expect(page.locator("#notice")).to_have_text("Workbook opened locally.")

                    # Without folder write access a new file can only be downloaded.
                    fallback = browser.new_page(accept_downloads=True)
                    fallback.add_init_script(f"({OPFS})(null)")
                    fallback.route("**/api/status", lambda route: route.fulfill(json={"ok": True, "model": "fixture", "context": 8192}))
                    fallback.goto(base + "/work")
                    folder = work / "inputs"
                    folder.mkdir()
                    (folder / "a.pdf").write_bytes(fixture())
                    with fallback.expect_file_chooser() as chooser:
                        fallback.get_by_role("button", name="Choose folder").click()
                    chooser.value.set_files(str(folder))
                    fallback.get_by_role("button", name="New spreadsheet").click()
                    expect(fallback.locator("#notice")).to_have_text("Made Untitled spreadsheet.xlsx. This browser can only download it.")
                    with fallback.expect_download() as download:
                        fallback.get_by_role("button", name="Download").click()
                    assert download.value.suggested_filename == "Untitled spreadsheet - edited.xlsx"
                    assert not errors, errors
                    browser.close()
            except Exception:
                log.seek(0)
                print(log.read())
                raise
            finally:
                proc.terminate()
                proc.wait(timeout=10)
    print("Work home passed: kinds listed, new files made in the folder without replacing any, reopen from home, download-only fallback.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    smoke(parser.parse_args().binary.resolve())
