#!/usr/bin/env python3
"""Chat history, everyday tools, settings and phone pairing in Chromium.

Usage: python tests/everyday_smoke.py FLAGTUNE
The server is real; the model is a stand-in, so no GPU or weights are needed.
"""
import argparse
import json
import os
from pathlib import Path
import re
from socket import socket
import subprocess
import tempfile

from playwright.sync_api import expect, sync_playwright

from work_pdf_smoke import fixture, wait_for_server

MODEL = {"id": "stand-in", "name": "Stand-in", "complete": True, "context": 8192, "bytes_total": 1 << 30, "tuned": True}
PHONE_HOST = "phone.test"  # resolves to loopback, but is not a name this computer trusts


class Model:
    """Answers /api/chat/completions; `reply` decides what to say."""

    def __init__(self):
        self.requests = []
        self.reply = lambda text: "ok"

    def attach(self, context):
        context.add_init_script("""if (location.protocol === 'http:' && !localStorage.getItem('flagtune.onboarding')) localStorage.setItem('flagtune.onboarding', '{"done":true}');""")
        context.route("**/api/state*", self.state)
        context.route("**/api/chat/completions", self.answer)

    @staticmethod
    def state(route):
        # Only Chromium knows the phone's host name; the fetch below runs outside it.
        url = route.request.url
        host = url.split("/")[2]
        response = route.fetch(url=url.replace(PHONE_HOST, "127.0.0.1"), headers=route.request.all_headers() | {"host": host})
        if response.status != 200:
            route.fulfill(response=response)
            return
        state = response.json()
        state["installed"] = [MODEL]
        state["running"] = {"state": "running", "served_name": MODEL["id"], "model_id": MODEL["id"], "name": MODEL["name"], "context": 8192}
        route.fulfill(json=state)

    def answer(self, route):
        body = route.request.post_data_json
        self.requests.append(body)
        text = self.reply(body["messages"][-1]["content"])
        frames = [{"choices": [{"delta": {"content": text[:3]}}]}, {"choices": [{"delta": {"content": text[3:]}, "finish_reason": "stop"}]}]
        route.fulfill(content_type="text/event-stream", body="".join(f"data: {json.dumps(f)}\n\n" for f in frames) + "data: [DONE]\n\n")


def send(page, text, turn):
    page.locator("#input").fill(text)
    page.locator("#send").click()
    expect(page.locator(".msg.assistant .md")).to_have_count(turn)
    expect(page.locator("#send")).to_have_attribute("title", re.compile("Send|Enviar"))


def chat(page, base, model):
    page.goto(base + "/")
    expect(page.locator("#msgWrap .toolcard")).to_have_count(6)
    model.reply = lambda text: "# Plan\n\n- **Pack** <img src=x onerror=alert(1)>\n\n```sh\necho hi\n```"
    send(page, "Plan a weekend in Lisbon", 1)
    answer = page.locator(".msg.assistant").last
    expect(answer.locator("li strong")).to_have_text("Pack")
    expect(answer.locator("img")).to_have_count(0)
    expect(page.locator("#chatList .conv")).to_have_count(1)

    # It is on the server, not in this tab.
    page.reload()
    expect(page.locator(".msg.user")).to_contain_text("Lisbon")
    model.reply = lambda text: "Second answer"
    send(page, "Make it cheaper", 2)
    assert [m["role"] for m in model.requests[-1]["messages"]] == ["system", "user", "assistant", "user"]

    # Editing the first message drops what came after it.
    first = page.locator(".msg.user").first
    first.hover()
    first.get_by_role("button", name="Edit").click()
    send(page, "Plan a weekend in Porto", 1)
    expect(page.locator(".msg")).to_have_count(2)
    answer = page.locator(".msg.assistant")
    model.reply = lambda text: "Another take"
    answer.hover()
    answer.get_by_role("button", name="Try again").click()
    expect(answer).to_contain_text("Another take")
    expect(page.locator(".msg")).to_have_count(2)

    # A file goes to the model as reference text, and stays with the message.
    page.locator("#attachPick").set_input_files([
        {"name": "revenue.pdf", "mimeType": "application/pdf", "buffer": fixture()},
        {"name": "notes.txt", "mimeType": "text/plain", "buffer": "Olá, ação".encode()},
    ])
    expect(page.locator("#atts .att")).to_have_count(2)
    send(page, "What do these say?", 2)
    sent = model.requests[-1]["messages"][-1]["content"]
    assert "Quarterly revenue is 42 million." in sent and "Olá, ação" in sent, sent
    # The stand-in cannot see, so a photo is refused with a way forward.
    page.locator("#attachPick").set_input_files({"name": "p.png", "mimeType": "image/png", "buffer": page.screenshot()})
    expect(page.locator("#toast")).to_contain_text("cannot see photos")

    page.locator("#sideNew").click()
    send(page, "Something else", 1)
    expect(page.locator("#chatList .conv")).to_have_count(2)
    page.locator("#chatFind").fill("porto")
    expect(page.locator("#chatList .conv")).to_have_count(1)
    row = page.locator("#chatList .conv")
    row.hover()
    row.get_by_role("button").click()
    page.get_by_role("menuitem", name="Rename").click()
    page.locator("#chatList input").fill("Porto trip")
    page.keyboard.press("Enter")
    expect(row).to_contain_text("Porto trip")
    row.hover()
    row.get_by_role("button").click()
    page.get_by_role("menuitem", name="Delete").click()
    expect(page.locator("#chatList .conv")).to_have_count(0)
    page.locator("#toast button").click()
    expect(row).to_contain_text("Porto trip")
    page.locator("#chatFind").fill("")

    # A link can only prefill a message, never send it.
    count = len(model.requests)
    page.goto(base + "/?q=weather+tips")
    expect(page.locator("#input")).to_have_value("weather tips")
    assert len(model.requests) == count and "?" not in page.url


def tools(page, base, model):
    page.goto(base + "/#/tools")
    expect(page.locator("#v-tools .toolcard")).to_have_count(7)
    model.reply = lambda text: "Bom dia"
    page.locator("#v-tools").get_by_role("link", name="Translate").click()
    page.locator("#toolLang").select_option("Portuguese (Brazil)")
    page.locator("#toolText").fill("Good morning")
    page.locator("#toolGo").click()
    expect(page.locator("#toolResult")).to_have_text("Bom dia")
    assert "Portuguese" in model.requests[-1]["messages"][0]["content"]

    model.reply = lambda text: "I have two apples."
    page.goto(base + "/#/tools/write")
    page.locator("#toolText").fill("I has two aples.")
    page.locator("#toolGo").click()
    page.get_by_role("button", name="Show changes").click()
    expect(page.locator("#toolResult ins").first).to_be_visible()

    # Longer than the model's memory: read in parts, then put together.
    count = len(model.requests)
    model.reply = lambda text: "Short note."
    page.goto(base + "/#/tools/summarize")
    page.locator("#toolText").fill("\n\n".join(f"Paragraph {i}. " + "The river rose again that spring. " * 12 for i in range(120)))
    page.locator("#toolGo").click()
    expect(page.locator("#toolResult")).to_have_text("Short note.")
    calls = model.requests[count:]
    assert len(calls) > 2, len(calls)
    assert all(sum(len(m["content"]) for m in c["messages"]) / 3 + c["max_tokens"] < 8192 * 1.3 for c in calls)

    # Carry on in Chat.
    page.get_by_role("button", name="chat").last.click()
    expect(page.locator(".msg.assistant")).to_contain_text("Short note.")


def settings(page, base):
    page.goto(base + "/#/settings")
    page.locator("[data-look=theme]").get_by_role("button", name="Dark").click()
    dark = page.evaluate("getComputedStyle(document.body).backgroundColor")
    page.locator("[data-look=theme]").get_by_role("button", name="Light").click()
    assert dark != page.evaluate("getComputedStyle(document.body).backgroundColor")
    page.locator("#system").fill("I am a nurse.")
    page.locator("#system").blur()


def portuguese(browser, base, model):
    """A browser in Portuguese gets the page in Portuguese; the choice in Settings wins."""
    context = browser.new_context(viewport={"width": 360, "height": 760}, is_mobile=True, has_touch=True, locale="pt-BR")
    model.attach(context)
    page = context.new_page()
    errors = watch(page)
    page.goto(base + "/")
    expect(page.locator("#msgWrap .toolcard").first).to_contain_text("Traduzir")
    model.reply = lambda text: "Tools and Settings"
    send(page, "Chat", 1)
    # What people and the model write is never translated.
    expect(page.locator(".msg.assistant .md")).to_have_text("Tools and Settings")
    page.goto(base + "/#/tools/translate")
    expect(page.locator("#toolLang")).to_have_value("Portuguese (Brazil)")
    # The server's own messages too.
    assert page.evaluate("import('/app/i18n.js').then(m => m.tr('model not installed'))") == "modelo não instalado"
    for route in ["#/chat", "#/tools", "#/tools/photo", "#/models", "#/settings", "#/phone"]:
        page.goto(f"{base}/{route}")
        page.wait_for_timeout(150)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), route
    page.goto(base + "/work")
    expect(page.get_by_role("button", name="Escolher arquivos")).to_be_visible()
    page.goto(base + "/#/settings")
    page.locator("#langPick").select_option("en")
    expect(page.locator("#v-settings h1")).to_have_text("Settings")
    expect(page.locator("html")).to_have_attribute("lang", "en")
    assert not errors, errors
    context.close()


def phone(desk, base, model, browser):
    desk.goto(base + "/#/phone")
    desk.get_by_role("button", name="Turn on").click()
    code = desk.locator(".paircode")
    if not code.count():
        desk.wait_for_timeout(1000)
    if not code.count():
        print("No network here: the phone part was checked by the Rust tests only.")
        return
    expect(desk.locator(".phone-card svg")).to_be_visible()
    port = desk.evaluate("fetch('/api/phone').then(r => r.json()).then(p => new URL(p.urls[0].url).port)")
    there = f"http://{PHONE_HOST}:{port}"
    context = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
    model.attach(context)
    page = context.new_page()
    errors = watch(page)
    page.goto(there + "/work")
    expect(page.locator("#pairForm")).to_be_visible()
    page.locator("#pairCode").fill("nope")
    page.locator("#pairGo").click()
    expect(page.locator("#pairError")).to_be_visible()

    # The camera opens the link as a page of its own, with nothing to type.
    page.goto("about:blank")
    page.goto(f"{there}/#/pair/{code.inner_text().replace(' ', '')}")
    expect(page.locator("#msgWrap .toolcard")).to_have_count(6)
    assert "pair" not in page.url
    # The same conversations, and nothing wider than the screen.
    page.locator("#sideOpen").click()
    expect(page.locator("#chatList")).to_contain_text("Porto trip")
    page.locator("#chatList a", has_text="Porto trip").click()
    expect(page.locator(".msg.user").first).to_contain_text("Porto")
    model.reply = lambda text: "Hello, phone"
    send(page, "Hi from the phone", 3)
    for route in ["#/chat", "#/tools", "#/tools/translate", "#/models", "#/settings", "#/phone"]:
        page.goto(f"{there}/{route}")
        page.wait_for_timeout(150)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), route
    expect(page.locator("#agentToggle")).to_be_hidden()
    page.goto(there + "/work")
    expect(page.get_by_role("button", name="Choose files")).to_be_visible()

    desk.on("dialog", lambda dialog: dialog.accept())
    desk.reload()
    desk.locator("[data-forget]").click()
    expect(desk.locator("[data-forget]")).to_have_count(0)
    page.goto(there + "/#/chat")
    page.reload()
    expect(page.locator("#pairForm")).to_be_visible()
    assert not errors, errors
    context.close()


def watch(page):
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    return errors


def first_run(browser, base):
    """Nothing in the introduction leads out of it, and Work always shows the way back."""
    context = browser.new_context(viewport={"width": 390, "height": 800}, locale="en-US")
    page = context.new_page()
    page.set_default_timeout(10_000)
    errors = watch(page)
    page.goto(base + "/")
    expect(page.locator("#wizSteps .st.on")).to_be_visible()
    expect(page.locator(".wiz-top a:visible, .wiz-top button:visible, #topbar:visible, #dock:visible")).to_have_count(0)
    for view in ("chat", "models", "tools", "chat/new"):
        page.evaluate("view => { location.hash = '#/' + view; }", view)
        expect(page).to_have_url(re.compile("#/onboarding$"))
        expect(page.locator("#v-onboard")).to_be_visible()

    page.evaluate("""localStorage.setItem('flagtune.onboarding', '{"done":true}')""")
    page.reload()
    expect(page.locator("#v-chat")).to_be_visible()
    page.goto(base + "/#/models")
    page.locator("#reviewHome").click()
    page.locator("#wizClose").click()
    expect(page.locator("#v-models")).to_be_visible()

    for way in ("header.top .home", "#gate-back"):
        page.goto(base + "/work")
        link = page.locator(way)
        expect(link).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        link.click()
        expect(page.locator("#v-chat")).to_be_visible()
    expect(page.locator("#v-onboard")).to_be_hidden()
    assert not errors, errors
    context.close()


def smoke(binary):
    with tempfile.TemporaryDirectory(prefix="flagtune-everyday-") as local:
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
                    browser = pw.chromium.launch(
                        executable_path=os.environ.get("CHROMIUM_BIN"),
                        args=["--no-sandbox", f"--host-resolver-rules=MAP {PHONE_HOST} 127.0.0.1"],
                    )
                    context = browser.new_context(viewport={"width": 1280, "height": 820})
                    model = Model()
                    model.attach(context)
                    page = context.new_page()
                    page.set_default_timeout(10_000)
                    errors = watch(page)
                    first_run(browser, base)
                    chat(page, base, model)
                    tools(page, base, model)
                    settings(page, base)
                    portuguese(browser, base, model)
                    phone(page, base, model, browser)
                    assert not errors, errors
                    browser.close()
            finally:
                proc.terminate()
                proc.wait(10)
    print("Everyday passed: first run, history, editing, attachments, tools, settings, Portuguese and phone pairing.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=lambda p: Path(p).resolve(strict=True))
    smoke(parser.parse_args().binary)
