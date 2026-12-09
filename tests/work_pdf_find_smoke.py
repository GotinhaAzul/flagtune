#!/usr/bin/env python3
"""PDF reading in Work: find across pages, zoom, and keyboard paging."""
import argparse
from base64 import b64encode
import json
import os
from pathlib import Path
from socket import socket
import subprocess
import tempfile

from playwright.sync_api import expect, sync_playwright

from work_pdf_smoke import OPFS, wait_for_server

PAGES = [
    ["Annual report", "Revenue grew in every region."],
    ["Costs", "Nothing to see here."],
    ["Outlook", "Revenue should keep growing.", "More revenue next year."],
]


def three_pages():
    """A minimal PDF with one Helvetica text stream per page."""
    count = len(PAGES)
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
               f"<< /Type /Pages /Kids [{' '.join(f'{4 + 2 * i} 0 R' for i in range(count))}] /Count {count} >>".encode(),
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, lines in enumerate(PAGES):
        text = " 0 -28 Td ".join(f"({line}) Tj" for line in lines)
        stream = f"BT /F1 15 Tf 50 680 Td {text} ET".encode()
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 540 720] "
                       f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>".encode())
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
    data = bytearray(b"%PDF-1.4\n")
    offsets = []
    for n, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data.extend(f"{n} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(data)
    data.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        data.extend(f"{offset:010} 00000 n \n".encode())
    data.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return bytes(data)


def smoke(binary):
    inputs = json.dumps([["report.pdf", b64encode(three_pages()).decode()]])
    with tempfile.TemporaryDirectory(prefix="flagtune-find-") as local:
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
                    page.goto(base + "/work")
                    page.get_by_role("button", name="Choose folder").click()
                    page.locator("#home-files").get_by_role("button", name="report.pdf").click()
                    number = page.locator("#page-number")
                    expect(number).to_have_text("1 / 3")
                    expect(page.locator("#text-layer")).to_contain_text("Annual report")

                    # Keyboard paging, and it stops at the ends.
                    page.locator("#viewer").focus()
                    page.keyboard.press("PageDown")
                    expect(number).to_have_text("2 / 3")
                    page.keyboard.press("ArrowRight")
                    expect(number).to_have_text("3 / 3")
                    page.keyboard.press("ArrowRight")
                    expect(number).to_have_text("3 / 3")
                    page.keyboard.press("PageUp")
                    page.keyboard.press("ArrowLeft")
                    expect(number).to_have_text("1 / 3")

                    # Ctrl+F jumps to the find box; matches are case-insensitive and cross pages.
                    page.keyboard.press("Control+f")
                    find = page.get_by_role("searchbox", name="Find in PDF")
                    expect(find).to_be_focused()
                    find.fill("revenue")
                    find.press("Enter")
                    count = page.locator("#find-count")
                    expect(count).to_have_text("1 / 3")
                    expect(number).to_have_text("1 / 3")
                    hit = page.locator("#text-layer mark.find-hit.current")
                    expect(hit).to_have_text("Revenue")
                    find.press("Enter")
                    expect(count).to_have_text("2 / 3")
                    expect(number).to_have_text("3 / 3")
                    expect(page.locator("#text-layer mark.find-hit")).to_have_count(2)
                    expect(hit).to_have_text("Revenue")
                    find.press("Enter")
                    expect(count).to_have_text("3 / 3")
                    expect(hit).to_have_text("revenue")
                    find.press("Enter")
                    expect(count).to_have_text("1 / 3")
                    expect(number).to_have_text("1 / 3")
                    find.press("Shift+Enter")
                    expect(count).to_have_text("3 / 3")
                    expect(number).to_have_text("3 / 3")
                    # Typing in the box doesn't turn pages.
                    find.press("ArrowLeft")
                    expect(number).to_have_text("3 / 3")
                    # Highlights don't change the text the selection tools read.
                    expect(page.locator("#text-layer")).to_contain_text("More revenue next year.")
                    find.fill("missing words")
                    find.press("Enter")
                    expect(count).to_have_text("No matches")
                    expect(page.locator("#text-layer mark.find-hit")).to_have_count(0)
                    find.press("Escape")
                    expect(find).to_have_value("")
                    expect(count).to_have_text("")

                    # Zoom grows the page and Fit puts it back.
                    canvas = page.locator("#canvas").first
                    width = canvas.bounding_box()["width"]
                    page.get_by_role("button", name="Zoom in").click()
                    expect(page.locator("#zoom-fit")).not_to_have_text("Fit")
                    page.wait_for_function("w => document.querySelector('#canvas').getBoundingClientRect().width > w * 1.2", arg=width)
                    page.get_by_role("button", name="Fit width").click()
                    expect(page.locator("#zoom-fit")).to_have_text("Fit")
                    page.wait_for_function("w => Math.abs(document.querySelector('#canvas').getBoundingClientRect().width - w) < 2", arg=width)
                    page.get_by_role("button", name="Zoom out").click()
                    page.wait_for_function("w => document.querySelector('#canvas').getBoundingClientRect().width < w * 0.9", arg=width)
                    assert not errors, errors
                    browser.close()
                print("Work PDF find smoke passed: keyboard paging, Ctrl+F, cross-page case-insensitive matches with wraparound, highlights, and zoom.")
            finally:
                proc.terminate()
                proc.wait(timeout=15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flagtune", type=lambda p: Path(p).resolve(strict=True))
    smoke(parser.parse_args().flagtune)
