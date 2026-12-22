#!/usr/bin/env python3
"""End-to-end Work smoke through the compiled Flagtune server and Chromium."""
import argparse
import base64
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from playwright.sync_api import expect, sync_playwright


def fixture(first="Quarterly revenue is 42 million.", second="PRIVATE TEXT OUTSIDE SELECTION"):
    stream = f"BT /F1 15 Tf 50 680 Td ({first}) Tj 0 -28 Td ({second}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 540 720] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream",
    ]
    data = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data.extend(f"{i} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(data)
    data.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        data.extend(f"{offset:010} 00000 n \n".encode())
    data.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return bytes(data)


SELECT = """() => {
  const spans = [...document.querySelectorAll('#text-layer span')];
  const span = spans.find(x => x.textContent === 'Quarterly revenue is 42 million.');
  if (!span) throw Error(spans.map(x => x.textContent).join('|'));
  const range = document.createRange();
  range.selectNodeContents(span);
  const selection = window.getSelection();
  selection.removeAllRanges();
  selection.addRange(range);
  document.dispatchEvent(new Event('selectionchange'));
}"""
NOTES = """async encoded => {
  const pdfjs = await import('/work/vendor/pdf.mjs');
  pdfjs.GlobalWorkerOptions.workerSrc = '/work/vendor/pdf.worker.mjs';
  const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
  const loading = pdfjs.getDocument({ data: bytes, isEvalSupported: false });
  const doc = await loading.promise;
  const page = await doc.getPage(1);
  const found = (await page.getAnnotations()).filter(a => a.subtype === 'Highlight');
  const text = (await page.getTextContent()).items.map(i => i.str).join(' ');
  await loading.destroy();
  return { found: found.map(a => [a.contentsObj.str, a.quadPoints.length]), text };
}"""
OPFS = """files => {
  if (files === null) {
    window.showDirectoryPicker = undefined;
    return;
  }
  window.testHandles = {};
  window.showDirectoryPicker = async () => {
    const root = await navigator.storage.getDirectory();
    const workspace = await root.getDirectoryHandle('Documents', { create: true });
    for (const [path, encoded] of files) {
      const parts = path.split('/'), name = parts.pop();
      let folder = workspace;
      for (const part of parts) folder = await folder.getDirectoryHandle(part, { create: true });
      const handle = await folder.getFileHandle(name, { create: true });
      const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
      const w = await handle.createWritable();
      await w.write(bytes);
      await w.close();
      window.testHandles[name] = handle;
    }
    return workspace;
  };
}"""
READ = """async () => Array.from(new Uint8Array(await (await window.testHandles['original.pdf'].getFile()).arrayBuffer()))"""
EDIT_EXTERNALLY = """async bytes => {
  const writer = await window.testHandles['original.pdf'].createWritable();
  await writer.write(new Uint8Array(bytes));
  await writer.close();
}"""


def wait_for_server(base, proc):
    http = build_opener(ProxyHandler({}))
    for _ in range(50):
        assert proc.poll() is None, "Flagtune exited"
        try:
            with http.open(base + "/health", timeout=2) as response:
                assert response.status == 200
            break
        except URLError:
            time.sleep(.1)
    else:
        raise AssertionError("Flagtune HTTP server did not start")
    # An unknown name for this server gets the pairing page, never Work itself.
    conn = HTTPConnection(base.removeprefix("http://"), timeout=2)
    conn.request("GET", "/work", headers={"Host": "untrusted.example"})
    response = conn.getresponse()
    assert (response.status, response.getheader("Location")) == (302, "/#/pair")
    conn.close()


def work_smoke(binary):
    with tempfile.TemporaryDirectory(prefix="flagtune-work-") as d:
        root = Path(d)
        original = fixture()
        fallback = root / "local-pdfs"
        fallback.mkdir()
        file = fallback / "quarterly-results.pdf"
        file.write_bytes(original)
        encoded = base64.b64encode(original).decode()
        planning = base64.b64encode(fixture("Plan calls for 50 million.", "SECOND PDF DETAIL")).decode()
        open_files = json.dumps([["original.pdf", encoded], ["Plans/planning2027.pdf", planning]])
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        env = os.environ | {"FLAGTUNE_STATE": str(root / "state"), "FLAGTUNE_MODELS": str(root / "models")}
        with (root / "flagtune.log").open("w+") as log:
            proc = subprocess.Popen([str(binary), "ui", "--port", str(port)], env=env, stdout=log, stderr=log)
            try:
                base = f"http://127.0.0.1:{port}"
                wait_for_server(base, proc)
                with sync_playwright() as pw:
                    browser = pw.chromium.launch(executable_path=os.environ.get("CHROMIUM_BIN"), args=["--no-sandbox"])
                    # This context simulates browser support for opening a writable handle,
                    # using Chromium's real origin-private FileSystemFileHandle and writer.
                    page = browser.new_page(accept_downloads=True)
                    page.on("pageerror", lambda err: print("Browser error:", err, flush=True))
                    page.add_init_script(f"({OPFS})({open_files})")
                    model_calls = []
                    def model_status(route):
                        model_calls.append(route.request.url)
                        route.fulfill(json={"ok": True, "model": "fixture", "context": context})
                    page.route("**/api/status", model_status)
                    context = 8192
                    requests = []
                    def local_response(route):
                        payload = route.request.post_data_json
                        requests.append(payload)
                        user = json.loads(payload["messages"][-1]["content"])
                        if "excerpt" in user:
                            assert user == {
                                "request": "Reescrever de forma natural",
                                "excerpt": "Quarterly revenue is 42 million.",
                            }, user
                            assert "PRIVATE TEXT" not in str(payload)
                            answer = "A receita do trimestre foi de 42 milhões."
                        elif user.get("attachments"):
                            assert "@original e compare com @planning2027" in user["question"], user
                            attachments = user["attachments"]
                            assert [a["alias"] for a in attachments] == ["@original", "@planning2027"], user
                            for a in attachments:
                                assert len(a["pages"]) == 1 and a["pages"][0]["page"] == 1, user
                            assert "Quarterly revenue is 42 million." in attachments[0]["pages"][0]["text"]
                            assert "PRIVATE TEXT OUTSIDE SELECTION" in attachments[0]["pages"][0]["text"]
                            assert "Plan calls for 50 million." in attachments[1]["pages"][0]["text"]
                            answer = "Resposta com os dois documentos."
                        else:
                            assert "PRIVATE TEXT" not in str(payload)
                            assert all("attachment" not in m["content"] for m in payload["messages"][1:])
                            answer = "Resposta sem o documento."
                        route.fulfill(json={"choices": [{"message": {"content": answer}}]})
                    page.route("**/api/chat/completions", local_response)
                    page.goto(base + "/work")
                    expect(page.locator("#workspace-gate").get_by_role("link", name="Back to Flagtune")).to_be_visible()
                    expect(page.get_by_role("button", name="Choose folder")).to_be_enabled(timeout=15000)
                    expect(page.get_by_role("button", name="Chat", exact=True)).to_have_count(0)
                    expect(page.get_by_role("button", name="Open PDF", exact=True)).to_have_count(0)
                    assert model_calls == [], model_calls
                    page.get_by_role("button", name="Choose folder").click()
                    expect(page.locator("#workspace-name")).to_have_text("Documents")
                    expect(page.get_by_role("button", name="Open PDF")).to_be_enabled()
                    page.get_by_role("button", name="Open PDF").click()
                    page.get_by_role("button", name="original.pdf", exact=True).click()
                    expect(page.locator("#notice")).to_have_text("PDF opened locally.")
                    expect(page.locator("#text-layer")).to_contain_text("Quarterly revenue")
                    page.get_by_role("button", name="Chat", exact=True).click()
                    expect(page.locator("#side-chat")).to_be_visible()
                    chat = page.locator("#work-chat-input")
                    send = page.locator("#work-chat-send")
                    expect(page.locator("#side-chat").get_by_role("button")).to_have_count(1)
                    chat.fill("Analise @original e compare com @pln27")
                    expect(page.get_by_role("option", name="@planning2027", exact=False)).to_be_visible()
                    chat.press("ArrowDown")
                    chat.press("Enter")
                    assert chat.input_value().strip() == "Analise @original e compare com @planning2027"
                    assert not requests
                    # The spreadsheet-like PDF was indexed, but never opened in the viewer.
                    expect(page.locator("#pdf-tabs").get_by_role("button", name="planning2027.pdf", exact=True)).to_have_count(0)
                    send.click()
                    expect(page.locator("#work-chat-log")).to_contain_text("Resposta com os dois documentos.")
                    expect(page.locator("#work-chat-log")).to_contain_text("Attached: original.pdf + planning2027.pdf")
                    chat.fill("E o que mais você pode fazer?")
                    send.click()
                    expect(page.locator("#work-chat-log")).to_contain_text("Resposta sem o documento.")
                    context = 400
                    chat.fill("Resuma @original")
                    send.click()
                    expect(page.locator(".work-chat-status")).to_contain_text("don’t fit in the local model")
                    assert len(requests) == 2, requests
                    context = 8192

                    # The selection pill sends only the excerpt, shows the result
                    # next to it, and never writes the PDF until Save is clicked.
                    expect(page.get_by_role("button", name="Open PDF")).to_be_enabled()
                    page.evaluate(SELECT)
                    expect(page.get_by_role("region", name="Rewrite this selection")).to_be_visible()
                    page.get_by_role("textbox", name="Ask about this selection").fill("Reescrever de forma natural")
                    page.get_by_role("button", name="Send selection request").click()
                    expect(page.locator("#inline-result")).to_have_text("A receita do trimestre foi de 42 milhões.")
                    assert len(requests) == 3
                    assert bytes(page.evaluate(READ)) == original
                    page.get_by_role("button", name="Use as comment").click()
                    expect(page.locator("#comments")).to_be_visible()
                    expect(page.locator("#note")).to_have_value("A receita do trimestre foi de 42 milhões.")
                    page.get_by_role("button", name="Save to original").click()
                    expect(page.locator("#notice")).to_have_text("Highlight and comment saved to the original.")
                    expect(page.locator("#saved-notes")).to_contain_text("A receita do trimestre foi de 42 milhões.")
                    if preview := os.environ.get("WORK_PDF_SCREENSHOT"):
                        page.screenshot(path=preview, full_page=True)
                    modified = bytes(page.evaluate(READ))
                    assert original != modified
                    parsed = page.evaluate(NOTES, base64.b64encode(modified).decode())
                    assert parsed["found"] == [["A receita do trimestre foi de 42 milhões.", 8]], parsed
                    assert "PRIVATE TEXT OUTSIDE SELECTION" in parsed["text"]
                    page.get_by_role("button", name="Undo last save").click()
                    expect(page.locator("#notice")).to_have_text("The original bytes were restored.")
                    assert bytes(page.evaluate(READ)) == original

                    # Outside edits after a save must win over Undo.
                    page.evaluate(SELECT)
                    page.locator("#note").fill("Second comment")
                    page.get_by_role("button", name="Save to original").click()
                    expect(page.locator("#notice")).to_have_text("Highlight and comment saved to the original.")
                    external = original + b"\n% external edit\n"
                    page.evaluate(EDIT_EXTERNALLY, list(external))
                    page.get_by_role("button", name="Undo last save").click()
                    expect(page.locator("#notice")).to_contain_text("changed outside Work")
                    assert bytes(page.evaluate(READ)) == external
                    page.close()

                    # A browser without a writable picker can still download a copy.
                    viewer = browser.new_page(accept_downloads=True)
                    viewer.add_init_script(f"({OPFS})(null)")
                    viewer.goto(base + "/work")
                    expect(viewer.get_by_role("button", name="Choose folder")).to_be_enabled(timeout=15000)
                    viewer.locator("#folder-input").set_input_files(str(fallback))
                    expect(viewer.get_by_role("button", name="Open PDF")).to_be_enabled(timeout=15000)
                    viewer.get_by_role("button", name="Open PDF").click()
                    viewer.get_by_role("button", name="quarterly-results.pdf", exact=True).click()
                    expect(viewer.locator("#notice")).to_have_text("PDF opened locally.")
                    expect(viewer.locator("#text-layer")).to_contain_text("Quarterly revenue")
                    viewer.get_by_role("button", name="Comments", exact=True).click()
                    expect(viewer.get_by_role("button", name="Open PDF")).to_be_enabled()
                    viewer.evaluate(SELECT)
                    viewer.locator("#note").fill("Copied annotation")
                    with viewer.expect_download() as dl:
                        viewer.get_by_role("button", name="Download annotated copy").click()
                    copied = dl.value.path().read_bytes()
                    parsed = viewer.evaluate(NOTES, base64.b64encode(copied).decode())
                    assert parsed["found"] == [["Copied annotation", 8]], parsed
                    assert file.read_bytes() == original
                    browser.close()
                print("Work PDF smoke passed: required folder, fuzzy selection of an unopened PDF, two explicit mentions, context gate, inline rewrite, annotated original, byte-exact undo, stale-file guard and copy fallback.")
            finally:
                proc.terminate()
                proc.wait(timeout=15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flagtune", type=lambda p: Path(p).resolve(strict=True))
    work_smoke(parser.parse_args().flagtune)
