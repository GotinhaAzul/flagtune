#!/usr/bin/env python3
"""Exercise workbook editing and page editing via Flagtune's compiled web UI."""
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
from pypdf import PdfReader, PdfWriter

from work_pdf_smoke import OPFS, fixture, wait_for_server


def make_fixtures():
    book = Workbook()
    book.active.title = "Budget"
    book.active.append([5, 7])
    book.create_sheet("Notes").append(["Example only"])
    stream = BytesIO()
    book.save(stream)
    pages = PdfWriter()
    for width in (160, 240, 300):
        pages.add_blank_page(width, 360)
    pdf = BytesIO()
    pages.write(pdf)
    return stream.getvalue(), pdf.getvalue()


def read_doc(page, name):
    result = page.evaluate(
        "async name => Array.from(new Uint8Array(await (await window.testHandles[name].getFile()).arrayBuffer()))", name
    )
    return bytes(result)


def wait_for_different_doc(page, name, previous):
    page.wait_for_function(
        """async ([name, before]) => {
          const now = new Uint8Array(await (await window.testHandles[name].getFile()).arrayBuffer());
          return now.length !== before.length || now.some((v, i) => v !== before[i]);
        }""",
        arg=[name, list(previous)],
    )


def smoke(binary):
    xlsx, pdf = make_fixtures()
    inputs = json.dumps([["budget.xlsx", b64encode(xlsx).decode()], ["plans.pdf", b64encode(pdf).decode()], ["summary.pdf", b64encode(fixture()).decode()]])
    with tempfile.TemporaryDirectory(prefix="flagtune-editors-") as local:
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
                    page.on("pageerror", lambda err: print("Browser error:", err, flush=True))
                    page.add_init_script(f"({OPFS})({inputs})")
                    # Cover the bundled ZIP inflater on browsers that lack deflate-raw.
                    page.add_init_script("Object.defineProperty(window, 'DecompressionStream', { value: undefined });")
                    page.route("**/api/status", lambda route: route.fulfill(json={"ok": True, "model": "fixture", "context": 8192}))
                    page.goto(base + "/work")
                    page.get_by_role("button", name="Choose folder").click()
                    page.get_by_role("button", name="Open file").click()
                    page.get_by_role("button", name="budget.xlsx", exact=True).click()
                    expect(page.locator("#notice")).to_have_text("Workbook opened locally.")
                    address = page.get_by_role("textbox", name="Cell or range address")
                    address.fill("A1:B1")
                    address.press("Enter")
                    expect(page.locator('[data-cell="A1"]')).to_have_attribute("aria-selected", "true")
                    expect(page.locator('[data-cell="B1"]')).to_have_attribute("aria-selected", "true")
                    page.get_by_role("button", name="Notes", exact=True).click()
                    expect(page.locator('[data-cell="A1"]')).to_have_text("Example only")
                    page.get_by_role("button", name="Budget", exact=True).click()
                    address.fill("C1")
                    address.press("Enter")
                    field = page.get_by_role("textbox", name="Cell value or formula")
                    field.fill("=SUM(A1:B1)")
                    field.press("Enter")
                    expect(page.locator('[data-cell="C1"]')).to_have_text("12")
                    assert read_doc(page, "budget.xlsx") == xlsx
                    page.get_by_role("button", name="Save", exact=True).click()
                    expect(page.locator("#notice")).to_have_text("Changes saved to the original.")
                    wait_for_different_doc(page, "budget.xlsx", xlsx)
                    saved = read_doc(page, "budget.xlsx")
                    formula = load_workbook(BytesIO(saved))["Budget"]["C1"].value
                    assert formula == "=SUM(A1:B1)", repr(formula)
                    assert load_workbook(BytesIO(saved), data_only=True)["Budget"]["C1"].value == 12
                    expect(page.get_by_role("button", name="Undo", exact=True)).to_be_enabled()
                    page.get_by_role("button", name="Undo", exact=True).click()
                    expect(page.locator("#notice")).to_have_text("The original bytes were restored.")
                    assert read_doc(page, "budget.xlsx") == xlsx

                    def answer(route):
                        payload = route.request.post_data_json
                        request = json.loads(payload["messages"][-1]["content"])
                        attached = request["attachments"]
                        assert [item["alias"] for item in attached] == ["@budget", "@summary"], request
                        assert "Budget" in attached[0]["pages"][0]["worksheetText"]
                        assert "42 million" in attached[1]["pages"][0]["text"]
                        route.fulfill(json={"choices": [{"message": {"content": "Compared the workbook and PDF."}}]})
                    page.route("**/api/chat/completions", answer)
                    page.get_by_role("button", name="Chat", exact=True).click()
                    page.locator("#work-chat-input").fill("Compare @budget and @summary")
                    page.locator("#work-chat-send").click()
                    expect(page.locator("#work-chat-log")).to_contain_text("Compared the workbook and PDF.")
                    page.get_by_role("button", name="Chat", exact=True).click()

                    page.get_by_role("button", name="Open file").click()
                    page.get_by_role("button", name="plans.pdf", exact=True).click()
                    expect(page.locator("#notice")).to_have_text("PDF opened locally.")
                    page.get_by_role("button", name="Pages", exact=True).click()
                    page.get_by_role("button", name="Move later", exact=True).click()
                    page.get_by_role("button", name="Rotate right", exact=True).click()
                    page.get_by_role("combobox", name="Page", exact=True).select_option(index=2)
                    page.get_by_role("button", name="Remove page", exact=True).click()
                    assert read_doc(page, "plans.pdf") == pdf
                    page.get_by_role("button", name="Save page changes", exact=True).click()
                    expect(page.locator("#notice")).to_have_text("Changes saved to the original.")
                    edited = PdfReader(BytesIO(read_doc(page, "plans.pdf")))
                    assert [int(p.mediabox.width) for p in edited.pages] == [240, 160]
                    assert [p.rotation for p in edited.pages] == [0, 90]
                    page.locator("#pdf-pages-undo").click()
                    expect(page.locator("#notice")).to_have_text("The original bytes were restored.")
                    assert read_doc(page, "plans.pdf") == pdf

                    # Narrow touch viewport: entering chat should leave the document
                    # visible and the composer reachable without summoning the keyboard.
                    narrow = browser.new_page(
                        viewport={"width": 390, "height": 780}, is_mobile=True, has_touch=True, color_scheme="light",
                    )
                    narrow.add_init_script(f"({OPFS})({inputs})")
                    narrow.goto(base + "/work")
                    narrow.get_by_role("button", name="Choose folder").click()
                    narrow.get_by_role("button", name="Open file").click()
                    narrow.get_by_role("button", name="summary.pdf", exact=True).click()
                    expect(narrow.locator("#text-layer")).to_contain_text("Quarterly revenue")
                    narrow.get_by_role("button", name="Chat", exact=True).click()
                    chat_input = narrow.get_by_role("textbox", name="Ask about the documents")
                    expect(chat_input).to_be_in_viewport()
                    expect(narrow.locator("#viewer")).to_be_in_viewport()
                    expect(chat_input).not_to_be_focused()
                    narrow.wait_for_function("document.fonts.check('14px Geist')")
                    assert narrow.locator("body").evaluate("(e) => getComputedStyle(e).color") == "rgb(27, 23, 48)"
                    chat_input.fill("Compare @budg")
                    expect(narrow.get_by_role("option", name="@budget", exact=False)).to_be_in_viewport()
                    chat_input.press("Enter")
                    expect(chat_input).to_have_value("Compare @budget ")
                    browser.close()
                print("Work editors passed: XLSX selection, formula and cached result, sheet tabs, cross-format mentions, original save and exact undo; PDF rotate, reorder, remove, save and exact undo.")
            finally:
                proc.terminate()
                proc.wait(timeout=15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flagtune", type=lambda p: Path(p).resolve(strict=True))
    smoke(parser.parse_args().flagtune)
