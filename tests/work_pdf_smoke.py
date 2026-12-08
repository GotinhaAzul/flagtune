#!/usr/bin/env python3
"""End-to-end Work smoke through the compiled Flagtune server and Chromium."""
import argparse
import base64
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from playwright.sync_api import expect, sync_playwright


def fixture():
    stream = (
        b"BT /F1 15 Tf 50 680 Td (Quarterly revenue is 42 million.) Tj "
        b"0 -28 Td (PRIVATE TEXT OUTSIDE SELECTION) Tj ET"
    )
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
OPFS = """encoded => {
  if (encoded === null) {
    window.showOpenFilePicker = undefined;
    return;
  }
  window.showOpenFilePicker = async () => {
    const root = await navigator.storage.getDirectory();
    const handle = await root.getFileHandle('original.pdf', { create: true });
    const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
    const w = await handle.createWritable();
    await w.write(bytes);
    await w.close();
    window.testHandle = handle;
    return [handle];
  };
}"""
READ = """async () => Array.from(new Uint8Array(await (await window.testHandle.getFile()).arrayBuffer()))"""
EDIT_EXTERNALLY = """async bytes => {
  const writer = await window.testHandle.createWritable();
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
    try:
        http.open(Request(base + "/work", headers={"Host": "untrusted.example"}), timeout=2)
    except HTTPError as err:
        assert err.code == 404
    else:
        raise AssertionError("Work did not reject the wrong Host")


def work_smoke(binary):
    with tempfile.TemporaryDirectory(prefix="flagtune-work-") as d:
        root = Path(d)
        original = fixture()
        file = root / "quarterly-results.pdf"
        file.write_bytes(original)
        encoded = base64.b64encode(original).decode()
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
                    page.add_init_script(f"({OPFS})({encoded!r})")
                    page.route("**/api/status", lambda route: route.fulfill(json={"ok": True, "model": "fixture"}))
                    requests = []
                    def local_response(route):
                        payload = route.request.post_data_json
                        requests.append(payload)
                        assert "Quarterly revenue is 42 million." in payload["messages"][-1]["content"]
                        assert "PRIVATE TEXT" not in str(payload)
                        route.fulfill(json={"choices": [{"message": {"content": "Confira a fonte deste número."}}]})
                    page.route("**/api/chat/completions", local_response)
                    page.goto(base + "/")
                    page.get_by_role("link", name="Open a PDF", exact=True).click()
                    expect(page.get_by_role("button", name="Open PDF")).to_be_enabled(timeout=15000)
                    page.get_by_role("button", name="Open PDF").click()
                    expect(page.locator("#notice")).to_have_text("PDF opened locally.")
                    expect(page.locator("#text-layer")).to_contain_text("Quarterly revenue")
                    page.evaluate(SELECT)
                    expect(page.locator("#selection")).to_have_text("Quarterly revenue is 42 million.")
                    page.locator("#ask").fill("What can I improve here?")
                    page.get_by_role("button", name="Ask local AI").click()
                    expect(page.locator("#note")).to_have_value("Confira a fonte deste número.")
                    assert len(requests) == 1
                    page.get_by_role("button", name="Save to original").click()
                    expect(page.locator("#notice")).to_have_text("Highlight and comment saved to the original.")
                    expect(page.locator("#saved-notes")).to_contain_text("Confira a fonte deste número.")
                    if preview := os.environ.get("WORK_PDF_SCREENSHOT"):
                        page.screenshot(path=preview, full_page=True)
                    modified = bytes(page.evaluate(READ))
                    assert original != modified
                    parsed = page.evaluate(NOTES, base64.b64encode(modified).decode())
                    assert parsed["found"] == [["Confira a fonte deste número.", 8]], parsed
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
                    expect(viewer.get_by_role("button", name="Open PDF")).to_be_enabled(timeout=15000)
                    viewer.locator("#file").set_input_files(str(file))
                    expect(viewer.locator("#notice")).to_have_text("PDF opened locally.")
                    expect(viewer.locator("#text-layer")).to_contain_text("Quarterly revenue")
                    viewer.evaluate(SELECT)
                    viewer.locator("#note").fill("Copied annotation")
                    with viewer.expect_download() as dl:
                        viewer.get_by_role("button", name="Download annotated copy").click()
                    copied = dl.value.path().read_bytes()
                    parsed = viewer.evaluate(NOTES, base64.b64encode(copied).decode())
                    assert parsed["found"] == [["Copied annotation", 8]], parsed
                    assert file.read_bytes() == original
                    browser.close()
                print("Work PDF smoke passed: render, selection-only prompt, annotated original, byte-exact undo, stale-file guard and copy fallback.")
            finally:
                proc.terminate()
                proc.wait(timeout=15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flagtune", type=lambda p: Path(p).resolve(strict=True))
    work_smoke(parser.parse_args().flagtune)
