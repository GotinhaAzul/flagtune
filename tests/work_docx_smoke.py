#!/usr/bin/env python3
"""Work's DOCX editor: lossless round trip, ghost text, rewrites, new documents and chat mentions."""
import argparse
from base64 import b64encode
from io import BytesIO
import json
import os
from pathlib import Path
import re
from socket import socket
import struct
import subprocess
import tempfile
import zipfile
import zlib

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches
from playwright.sync_api import expect, sync_playwright

from work_pdf_smoke import OPFS, wait_for_server


def png(width=40, height=24):
    raw = b"".join(b"\x00" + bytes([120, 90, 255]) * width for _ in range(height))
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def fixture():
    doc = Document()
    doc.add_heading("Quarterly plan", 0)
    doc.add_heading("Goals", level=1)
    para = doc.add_paragraph("We will ship the new editor and ")
    para.add_run("grow revenue").bold = True
    para.add_run(" by ten percent.")
    doc.add_paragraph("First bullet", style="List Bullet")
    doc.add_paragraph("Second bullet", style="List Bullet")
    table = doc.add_table(rows=2, cols=2)
    for (row, col), text in {(0, 0): "Metric", (0, 1): "Target", (1, 0): "Revenue", (1, 1): "42"}.items():
        table.cell(row, col).text = text
    doc.add_picture(BytesIO(png()), width=Inches(1))
    link = doc.add_paragraph("See ")
    anchor = OxmlElement("w:hyperlink")
    anchor.set(qn("r:id"), doc.part.relate_to("https://example.com", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True))
    run, text = OxmlElement("w:r"), OxmlElement("w:t")
    text.text = "the site"
    run.append(text)
    anchor.append(run)
    link._p.append(anchor)
    doc.add_paragraph("Closing paragraph stays untouched.")
    out = BytesIO()
    doc.save(out)
    return out.getvalue()


READ = """async name => { const root = await navigator.storage.getDirectory();
  const folder = await root.getDirectoryHandle('Documents');
  return Array.from(new Uint8Array(await (await (await folder.getFileHandle(name)).getFile()).arrayBuffer())); }"""
SELECT = """text => { const node = [...document.querySelectorAll('.write-page p')].find(p => p.textContent === text).firstChild;
  const range = document.createRange(); range.setStart(node, 0); range.setEnd(node, text.length);
  getSelection().removeAllRanges(); getSelection().addRange(range); }"""


def paragraphs(xml):
    return re.findall(r"<w:p[ >].*?</w:p>", xml, re.S)


def smoke(binary):
    original = fixture()
    inputs = json.dumps([["plan.docx", b64encode(original).decode()]])
    seen = []

    def model(route):
        body = json.loads(route.request.post_data)
        seen.append(body)
        system = body["messages"][0]["content"]
        if "continue" in system:
            reply = "...and launch it to beta testers."
        elif "clearly and naturally" in system:
            reply = "Here is the rewritten text:\n\"The first point.\""
        else:
            reply = "The plan ships an editor."
        route.fulfill(json={"choices": [{"message": {"content": reply}}]})

    with tempfile.TemporaryDirectory(prefix="flagtune-docx-") as local:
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
                    page = browser.new_page()
                    errors = []
                    page.on("pageerror", lambda err: errors.append(str(err)))
                    page.add_init_script(f"({OPFS})({inputs})")
                    page.route("**/api/status", lambda route: route.fulfill(json={"ok": True, "model": "fixture", "context": 8192}))
                    page.route("**/api/chat/completions", model)
                    page.goto(base + "/work")
                    page.get_by_role("button", name="Choose folder").click()
                    page.get_by_role("button", name="plan.docx").click()
                    expect(page.locator("#notice")).to_have_text("Document opened locally.")
                    doc = page.get_by_role("textbox", name="Document text")
                    expect(doc.locator("[data-style=title]")).to_have_text("Quarterly plan")
                    expect(doc.locator("[data-list=bullet]")).to_have_count(2)
                    expect(doc.locator(".doc-table td").nth(3)).to_have_text("42")
                    expect(doc.locator(".doc-locked img")).to_have_count(1)
                    expect(doc.locator(".doc-locked", has_text="See the site")).to_have_attribute("contenteditable", "false")

                    # Ghost text appears after a pause at the end of a paragraph; Tab accepts it.
                    doc.locator("p", has_text="We will ship").click()
                    page.keyboard.press("End")
                    page.keyboard.type(" Soon")
                    ghost = doc.locator(".doc-ghost")
                    expect(ghost).to_have_attribute("data-text", " and launch it to beta testers.")
                    assert seen[-1]["max_tokens"] <= 32 and seen[-1]["stop"] == ["\n"]
                    page.keyboard.press("Tab")
                    expect(ghost).to_have_count(0)
                    expect(doc.locator("p", has_text="We will ship")).to_contain_text("Soon and launch it to beta testers.")
                    page.keyboard.press("Enter")
                    page.keyboard.type("Brand new line.")
                    page.keyboard.press("Escape")

                    # A rewrite is a proposal: preview, then accept.
                    page.evaluate(SELECT, "First bullet")
                    assist = page.get_by_role("dialog", name="Rewrite selected text")
                    assist.get_by_role("button", name="Improve").click()
                    expect(assist.locator("ins")).to_have_text("The first point.")
                    expect(assist.locator("del")).to_have_text("First bullet")
                    assist.get_by_role("button", name="Accept").click()
                    expect(doc.locator("[data-list=bullet]").first).to_have_text("The first point.")

                    page.keyboard.press("Control+s")
                    expect(page.locator("#notice")).to_have_text("Changes saved to the original.")
                    saved = bytes(page.evaluate(READ, "plan.docx"))
                    reread = Document(BytesIO(saved))
                    texts = [(p.style.name, p.text) for p in reread.paragraphs]
                    assert ("Normal", "We will ship the new editor and grow revenue by ten percent. Soon and launch it to beta testers.") in texts, texts
                    assert ("Normal", "Brand new line.") in texts, texts
                    assert ("List Bullet", "The first point.") in texts, texts
                    assert ("List Bullet", "Second bullet") in texts, texts
                    assert [r.bold for r in reread.paragraphs[2].runs][:2] == [None, True]
                    assert [[c.text for c in row.cells] for row in reread.tables[0].rows] == [["Metric", "Target"], ["Revenue", "42"]]
                    before, after = zipfile.ZipFile(BytesIO(original)), zipfile.ZipFile(BytesIO(saved))
                    assert after.testzip() is None
                    for name in before.namelist():
                        if name != "word/document.xml":
                            assert before.read(name) == after.read(name), name
                    old, new = paragraphs(before.read("word/document.xml").decode()), paragraphs(after.read("word/document.xml").decode())
                    assert sum(p in new for p in old) == len(old) - 2, "untouched paragraphs must keep their exact XML"

                    # A new document: title, heading and a numbered list.
                    page.get_by_role("button", name="Folder home").click()
                    page.get_by_role("button", name="New document").click()
                    expect(page.locator("#notice")).to_have_text("Made Untitled document.docx in Documents.")
                    page.keyboard.type("Launch notes")
                    page.keyboard.press("Enter")
                    page.keyboard.type("Steps")
                    page.get_by_role("combobox", name="Paragraph style").select_option("h1")
                    page.keyboard.press("End")
                    page.keyboard.press("Enter")
                    page.keyboard.type("Write it")
                    page.get_by_role("button", name="Numbered list").click()
                    page.keyboard.press("Enter")
                    page.keyboard.type("Ship it")
                    page.keyboard.press("Enter")
                    page.keyboard.press("Enter")
                    page.keyboard.type("Done.")
                    page.get_by_role("button", name="Save", exact=True).click()
                    expect(page.locator("#notice")).to_have_text("Changes saved to the original.")
                    fresh = Document(BytesIO(bytes(page.evaluate(READ, "Untitled document.docx"))))
                    rows = [(p.style.name, p.text, p._p.pPr is not None and p._p.pPr.numPr is not None) for p in fresh.paragraphs]
                    assert rows == [("Title", "Launch notes", False), ("Heading 1", "Steps", False), ("Normal", "Write it", True),
                                    ("Normal", "Ship it", True), ("Normal", "Done.", False)], rows

                    # Mentioning a document attaches its text, never the file.
                    page.get_by_role("button", name="Chat").click()
                    page.get_by_role("textbox", name="Ask about the documents").fill("Summarize @plan")
                    page.get_by_role("button", name="Send").click()
                    expect(page.locator(".work-chat-assistant").last).to_contain_text("The plan ships an editor.")
                    attached = json.loads(seen[-1]["messages"][-1]["content"])["attachments"]
                    assert "# Quarterly plan" in attached[0]["pages"][0]["documentText"]
                    assert "Metric\tTarget" in attached[0]["pages"][0]["documentText"]
                    assert not errors, errors
                    browser.close()
            except Exception:
                log.seek(0)
                print(log.read())
                raise
            finally:
                proc.terminate()
                proc.wait(timeout=10)
    print("Work DOCX passed: untouched XML kept, ghost text, accepted rewrite, styles and lists, new document, chat mention.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    smoke(parser.parse_args().binary.resolve())
