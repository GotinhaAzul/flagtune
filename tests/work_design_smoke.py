#!/usr/bin/env python3
"""Work's Design editor: templates, brief-to-text, editing, palettes, export, save and reopen."""
import argparse
from base64 import b64decode, b64encode
import json
import os
from pathlib import Path
import re
from socket import socket
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from playwright.sync_api import expect, sync_playwright

from work_pdf_smoke import OPFS, fixture, wait_for_server

READ = """async name => { const root = await navigator.storage.getDirectory();
  const folder = await root.getDirectoryHandle('Documents');
  return Array.from(new Uint8Array(await (await (await folder.getFileHandle(name)).getFile()).arrayBuffer())); }"""
REPLY = "Sure, here it is:\n**HEADLINE:** Oak School Bake Sale\nSUBHEAD: Homemade treats for a good cause\nDETAILS: Saturday 10 to 2 in the gym. Cookies $2.\nBUTTON: Come hungry\nFOOTER: Location details not provided"


def smoke(binary):
    inputs = json.dumps([["notes.pdf", b64encode(fixture()).decode()]])
    seen = []

    def model(route):
        body = json.loads(route.request.post_data)
        seen.append(body)
        reply = REPLY if "graphic design" in body["messages"][0]["content"] else "Bake sale!"
        route.fulfill(json={"choices": [{"message": {"content": reply}}]})

    with tempfile.TemporaryDirectory(prefix="flagtune-design-") as local:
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
                    page = browser.new_page(viewport={"width": 1400, "height": 900}, accept_downloads=True)
                    errors = []
                    page.on("pageerror", lambda err: errors.append(str(err)))
                    page.add_init_script(f"({OPFS})({inputs})")
                    page.route("**/api/status", lambda route: route.fulfill(json={"ok": True, "model": "fixture", "context": 8192}))
                    page.route("**/api/chat/completions", model)
                    page.goto(base + "/work")
                    page.get_by_role("button", name="Choose folder").click()
                    page.get_by_role("button", name="New design").click()
                    expect(page.locator("#notice")).to_have_text("Made Untitled design.design.svg in Documents.")
                    picker = page.get_by_role("dialog", name="Start a design")
                    picker.get_by_role("button", name="Event poster").click()
                    expect(picker).to_be_hidden()
                    canvas = page.get_by_role("img", name="Design canvas")
                    expect(canvas.locator("text")).to_have_count(5)

                    page.get_by_role("textbox", name="Design brief").fill("Bake sale at Oak School, Saturday 10-2, cookies $2")
                    page.get_by_role("button", name="Fill the text").click()
                    expect(page.locator(".design-status")).to_have_text("Filled 4 text layers. Ctrl+Z restores the previous text.")
                    assert "Bake sale at Oak School" in seen[-1]["messages"][-1]["content"]
                    assert seen[-1]["chat_template_kwargs"] == {"enable_thinking": False}
                    expect(canvas.locator("text").nth(0)).to_have_text("Oak SchoolBake Sale")
                    # The model's "not provided" filler leaves the template footer alone.
                    expect(canvas.locator("text").nth(4)).to_have_text("riverside.example")
                    page.keyboard.press("Control+z")
                    expect(canvas.locator("text").nth(0)).to_contain_text("summer")
                    page.keyboard.press("Control+Shift+z")
                    expect(canvas.locator("text").nth(0)).to_have_text("Oak SchoolBake Sale")

                    # Select by clicking, move with arrows, delete and restore.
                    box = canvas.locator("text").nth(0).bounding_box()
                    page.mouse.click(box["x"] + 30, box["y"] + box["height"] / 2)
                    inspector = page.get_by_role("complementary", name="Design properties")
                    expect(inspector.get_by_role("heading", name="Headline")).to_be_visible()
                    x0 = float(inspector.get_by_role("spinbutton", name="X", exact=True).input_value())
                    page.keyboard.press("Shift+ArrowRight")
                    expect(inspector.get_by_role("spinbutton", name="X", exact=True)).to_have_value(str(round(x0 + 10)))
                    page.keyboard.press("Delete")
                    expect(canvas.locator("text")).to_have_count(4)
                    page.keyboard.press("Control+z")
                    expect(canvas.locator("text")).to_have_count(5)

                    # Draw a rectangle with the tool.
                    page.keyboard.press("Escape")
                    page.keyboard.press("r")
                    cb = canvas.bounding_box()
                    page.mouse.move(cb["x"] + 40, cb["y"] + 40)
                    page.mouse.down()
                    page.mouse.move(cb["x"] + 140, cb["y"] + 110, steps=4)
                    page.mouse.up()
                    expect(canvas.locator("rect[id]")).to_have_count(3)
                    page.keyboard.press("Escape")
                    page.get_by_role("button", name="Ocean palette").click()
                    expect(canvas.locator("rect").first).to_have_attribute("fill", "#0e1b2c")

                    with page.expect_download() as png:
                        page.get_by_role("button", name="PNG").click()
                    assert png.value.suggested_filename == "Untitled design.png"
                    assert Path(png.value.path()).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
                    with page.expect_download() as pdf:
                        page.get_by_role("button", name="PDF").click()
                    assert Path(pdf.value.path()).read_bytes()[:5] == b"%PDF-"

                    page.keyboard.press("Control+s")
                    expect(page.locator("#notice")).to_have_text("Changes saved to the original.")
                    saved = bytes(page.evaluate(READ, "Untitled design.design.svg")).decode()
                    root = ET.fromstring(saved.split("\n", 1)[1])
                    assert root.tag == "{http://www.w3.org/2000/svg}svg" and root.get("viewBox") == "0 0 1080 1350"
                    assert "Oak School" in saved and "<script" not in saved
                    meta = re.search(r'encoding="base64">([^<]+)<', saved).group(1)
                    scene = json.loads(b64decode(meta))
                    assert scene["palette"]["name"] == "Ocean" and len(scene["elements"]) == 9

                    page.get_by_role("button", name="Close Untitled design.design.svg").click()
                    page.get_by_role("button", name="Untitled design.design.svg").click()
                    expect(canvas.locator("text").nth(0)).to_have_text("Oak SchoolBake Sale")
                    expect(page.get_by_role("dialog", name="Start a design")).to_be_hidden()

                    page.get_by_role("button", name="Chat").click()
                    page.get_by_role("textbox", name="Ask about the documents").fill("Check the spelling in @untitled_design")
                    page.get_by_role("button", name="Send").click()
                    expect(page.locator(".work-chat-assistant").last).to_contain_text("Bake sale!")
                    attached = json.loads(seen[-1]["messages"][-1]["content"])["attachments"][0]["pages"][0]["designText"]
                    assert attached.startswith("headline: Oak School Bake Sale"), attached
                    assert not errors, errors
                    browser.close()
            except Exception:
                log.seek(0)
                print(log.read())
                raise
            finally:
                proc.terminate()
                proc.wait(timeout=10)
    print("Work design passed: template, brief-to-text with filler ignored, undo/redo, select/move/delete, draw, palette, PNG/PDF export, SVG save and reopen, chat mention.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    smoke(parser.parse_args().binary.resolve())
