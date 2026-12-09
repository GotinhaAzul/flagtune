#!/usr/bin/env python3
"""Exercise plain Chat in Chromium using a real local GGUF and fixture search results.

Usage: python tests/chat_web_search_smoke.py FLAGTUNE LLAMA_SERVER GGUF
Requires Playwright and Chromium. Set CHROMIUM to use an existing executable.
The search HTTP contract is exercised separately by the Rust server tests.
"""
import contextlib
import os
from pathlib import Path
import sys
import tempfile

from playwright.sync_api import expect, sync_playwright

from totality_agent_smoke import port, request, start, until


def run(binary, llama, model):
    with tempfile.TemporaryDirectory(prefix="flagtune-web-search-") as path:
        root = Path(path)
        local, backend = port(), port()
        while local == backend:
            backend = port()
        base = f"http://127.0.0.1:{local}"
        with start(binary, root, "serve", str(model), "--llama-bin", str(llama.parent),
                   "--port", str(local), "--backend-port", str(backend),
                   "--context", "4096", "--startup-timeout", "60") as app:
            try:
                until("the local model", lambda: request(base, "/api/status")["ok"], app)
                exercise(base)
            finally:
                with contextlib.suppress(OSError, AssertionError):
                    request(base, "/api/stop", {})


def exercise(base):
    searches, completions = [], []
    excerpt = "The mascot's name is Cedar."
    prompt = "What is the mascot's name? Answer using one word."
    fixture = {"results": [{"title": "Club announcement", "url": "https://example.org/club", "snippet": excerpt}]}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
        page = browser.new_page(viewport={"width": 390, "height": 844})
        page.add_init_script("""localStorage.setItem('flagtune.onboarding', '{"done":true}');""")

        def lookup(route):
            searches.append(route.request.post_data_json)
            if searches[-1]["query"] == "Provider error":
                route.fulfill(status=502, json={"error": "DuckDuckGo is unavailable."})
            else:
                route.fulfill(json=fixture)

        page.route("**/api/chat/web-search", lookup)
        page.on("request", lambda req: completions.append(req.post_data_json)
                if req.url.endswith("/api/chat/completions") else None)
        page.goto(base + "/#/chat")
        toggle = page.locator("#webSearchToggle")
        message = page.locator("#input")
        expect(toggle).to_be_enabled()
        expect(toggle).to_have_attribute("aria-pressed", "false")

        def send(text, turn):
            message.fill(text)
            page.locator("#send").click()
            expect(page.locator(".msg.assistant")).to_have_count(turn)
            expect(page.locator("#send")).to_have_attribute("title", "Send", timeout=60_000)

        send("Say hello in one word.", 1)
        assert not searches
        assert len(completions) == 1

        toggle.click()
        expect(toggle).to_have_attribute("aria-pressed", "true")
        send(prompt, 2)
        expect(toggle).to_have_attribute("aria-pressed", "false")
        assert searches == [{"query": prompt}]
        assert len(completions) == 2
        assert excerpt in completions[-1]["messages"][-1]["content"]
        assert page.locator(".msg.assistant .bubble").last.inner_text().strip()
        page.get_by_text("Web sources", exact=True).click()
        expect(page.get_by_role("link", name="[1] Club announcement")).to_have_attribute("href", "https://example.org/club")

        send("Say goodbye in one word.", 3)
        assert len(searches) == 1
        assert len(completions) == 3
        # The answer may quote the source, but the raw lookup payload is not replayed.
        assert [m["content"] for m in completions[-1]["messages"] if m["role"] == "user"] == [
            "Say hello in one word.", prompt, "Say goodbye in one word."
        ]

        toggle.click()
        send("Provider error", 4)
        expect(page.get_by_text("DuckDuckGo is unavailable.", exact=True)).to_be_visible()
        assert len(completions) == 3
        expect(message).to_have_value("Provider error")
        expect(toggle).to_have_attribute("aria-pressed", "false")
        expect(page.get_by_role("link", name="Open DuckDuckGo in browser")).to_have_attribute(
            "href", "https://duckduckgo.com/?q=Provider+error"
        )
        send("Provider error", 5)
        assert len(completions) == 4
        assert len(searches) == 2

        toggle.click()
        page.locator("#agentToggle").click()
        expect(toggle).to_be_hidden()
        page.locator("#agentToggle").click()
        expect(toggle).to_have_attribute("aria-pressed", "false")
        page.reload()
        expect(toggle).to_have_attribute("aria-pressed", "false")
        page.goto(base + "/work")
        expect(toggle).to_have_count(0)
        assert len(searches) == 2
        browser.close()
    print("Chat passed: one-shot toggle, local answers, source links, failure, browser fallback and mode isolation.")


if __name__ == "__main__":
    run(*(Path(arg).resolve(strict=True) for arg in sys.argv[1:]))
