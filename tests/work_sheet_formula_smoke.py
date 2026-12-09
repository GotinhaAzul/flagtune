#!/usr/bin/env python3
"""Work's spreadsheet formulas: wider functions, cross-sheet refs, Excel prefixes and formulas from words."""
import argparse
from base64 import b64encode
from io import BytesIO
import json
import os
from pathlib import Path
from socket import socket
import subprocess
import tempfile
import zipfile

from openpyxl import Workbook, load_workbook
from playwright.sync_api import expect, sync_playwright

from work_pdf_smoke import OPFS, wait_for_server


def fixture():
    book = Workbook()
    sheet = book.active
    sheet.title = "Budget"
    for row in [["Item", "Q1", "Q2", "Region"], ["Rent", 1200, 1250, "North"], ["Food", 400, 420, "South"], ["Fun", 150, 99, "North"]]:
        sheet.append(row)
    sheet["F1"] = '=SUMIF(D2:D4,"North",B2:B4)'
    sheet["F2"] = "=_xlfn.XLOOKUP(\"Food\",A2:A4,C2:C4)"
    rates = book.create_sheet("Rates")
    rates["A1"], rates["B1"] = "Tax", 0.1
    out = BytesIO()
    book.save(out)
    return out.getvalue()


def smoke(binary):
    inputs = json.dumps([["budget.xlsx", b64encode(fixture()).decode()]])
    seen = []

    def model(route):
        body = json.loads(route.request.post_data)
        seen.append(body)
        route.fulfill(json={"choices": [{"message": {"content": "I think it is =COUNTIF(D2:D4,\"North\")? Wait, yes."}}]})

    with tempfile.TemporaryDirectory(prefix="flagtune-formula-") as local:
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
                    page.get_by_role("button", name="budget.xlsx").click()
                    expect(page.locator("#notice")).to_have_text("Workbook opened locally.")
                    # Formulas that used to make the workbook read-only now calculate.
                    expect(page.get_by_role("button", name="Save", exact=True)).to_be_visible()
                    expect(page.locator('td[data-cell="F1"]')).to_have_text("1350")
                    expect(page.locator('td[data-cell="F2"]')).to_have_text("420")
                    address = page.get_by_role("textbox", name="Cell or range address")
                    value = page.get_by_role("textbox", name="Cell value or formula")
                    address.fill("F2")
                    address.press("Enter")
                    expect(value).to_have_value('=XLOOKUP("Food",A2:A4,C2:C4)')
                    address.fill("F3")
                    address.press("Enter")
                    value.fill('=ROUND(Rates!B1*B2,0)&" tax"')
                    value.press("Enter")
                    expect(page.locator('td[data-cell="F3"]')).to_have_text("120 tax")
                    address.fill("F4")
                    address.press("Enter")
                    value.fill('=IF(AND(B3>300,D3="South"),UPPER(A3),"no")')
                    value.press("Enter")
                    expect(page.locator('td[data-cell="F4"]')).to_have_text("FOOD")
                    address.fill("F5")
                    address.press("Enter")
                    value.fill("=INDIRECT(\"A1\")")
                    value.press("Enter")
                    expect(page.locator(".work-sheet-status")).to_have_text("Work doesn’t support INDIRECT yet.")
                    value.press("Escape")

                    # Formula from words: the chatty reply is reduced to a formula that parses, with a preview.
                    address.fill("F6")
                    address.press("Enter")
                    page.get_by_role("button", name="Describe a formula in words").click()
                    page.get_by_role("textbox", name="Describe the formula you want").fill("how many rows are North")
                    page.get_by_role("button", name="Write", exact=True).click()
                    result = page.locator(".work-sheet-ask-result")
                    expect(result.locator("code")).to_have_text('=COUNTIF(D2:D4,"North")')
                    expect(result).to_contain_text("→ 2")
                    prompt = seen[-1]["messages"][-1]["content"]
                    assert 'B = "Q1": numbers in B2:B4' in prompt and "goes in F6" in prompt, prompt
                    result.get_by_role("button", name="Insert in F6").click()
                    expect(page.locator('td[data-cell="F6"]')).to_have_text("2")

                    page.get_by_role("button", name="Save", exact=True).click()
                    expect(page.locator("#notice")).to_have_text("Changes saved to the original.")
                    saved = bytes(page.evaluate("async () => Array.from(new Uint8Array(await (await window.testHandles['budget.xlsx'].getFile()).arrayBuffer()))"))
                    book = load_workbook(BytesIO(saved))
                    sheet = book["Budget"]
                    assert sheet["F3"].value == '=ROUND(Rates!B1*B2,0)&" tax"', sheet["F3"].value
                    assert sheet["F6"].value == '=COUNTIF(D2:D4,"North")'
                    xml = zipfile.ZipFile(BytesIO(saved)).read("xl/worksheets/sheet1.xml").decode()
                    assert "_xlfn.XLOOKUP" in xml, "newer functions keep the prefix Excel expects"
                    cached = load_workbook(BytesIO(saved), data_only=True)["Budget"]
                    assert cached["F4"].value == "FOOD" and cached["F6"].value == 2, (cached["F4"].value, cached["F6"].value)
                    assert not errors, errors
                    browser.close()
            except Exception:
                log.seek(0)
                print(log.read())
                raise
            finally:
                proc.terminate()
                proc.wait(timeout=10)
    print("Work sheet formulas passed: conditional and lookup formulas editable, cross-sheet refs, Excel prefixes kept, unsupported named, formula from words with preview, cached results saved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    smoke(parser.parse_args().binary.resolve())
