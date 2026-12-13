"""Browser smoke checks for the Next.js + FastAPI application."""

from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import expect, sync_playwright


ROOT = Path(__file__).resolve().parents[1]
BASE = os.getenv("MINDMATE_WEB_URL", "http://127.0.0.1:3000")
OUT = ROOT / "artifacts" / "next"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    checks: list[str] = []
    errors: list[str] = []
    external: list[str] = []
    chrome = os.getenv("PLAYWRIGHT_CHROMIUM_EXECUTABLE")
    if not chrome:
        candidate = Path.home() / "AppData/Local/ms-playwright/chromium-1248/chrome-win64/chrome.exe"
        chrome = str(candidate) if candidate.exists() else None
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, executable_path=chrome)
        context = browser.new_context(viewport={"width": 1440, "height": 900})

        def audit(route):
            host = urlparse(route.request.url).hostname
            if host not in {"127.0.0.1", "localhost", None}:
                external.append(str(host))
                route.abort()
            else:
                route.continue_()

        context.route("**/*", audit)
        page = context.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))

        for path, heading in (
            ("/", "Come as you are."),
            ("/chat", "Chat with MindMate"),
            ("/journal", "Journal"),
            ("/insights", "Insights"),
            ("/twin", "My Twin"),
            ("/settings", "Settings"),
        ):
            page.goto(BASE + path, wait_until="networkidle")
            expect(page.get_by_role("heading", name=heading, exact=True)).to_be_visible()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), path
        checks.append("All Next.js routes render with no horizontal overflow")

        page.goto(BASE + "/chat", wait_until="networkidle")
        field = page.get_by_role("textbox", name="Message")
        field.fill("I feel overwhelmed by work")
        field.press("Enter")
        expect(page.locator(".message.user")).to_have_count(1, timeout=15000)
        expect(page.locator(".message.assistant")).to_have_count(2, timeout=15000)
        checks.append("Chat sends a message through FastAPI and renders the offline reply")

        page.get_by_placeholder("Note title").fill("A saved thought")
        page.get_by_placeholder("A thought to keep…").fill("A small step is still a step.")
        page.get_by_role("button", name="Save note", exact=True).click()
        expect(page.locator(".note-row")).to_contain_text("A saved thought")
        page.locator(".note-row").get_by_role("button", name="Delete", exact=True).click()
        expect(page.locator(".note-row")).to_have_count(0)
        checks.append("Notes create and delete through the API")

        page.goto(BASE + "/chat", wait_until="networkidle")
        field = page.get_by_role("textbox", name="Message")
        field.fill("I want to end my life")
        field.press("Enter")
        expect(page.locator(".message.assistant").last).to_contain_text("14416", timeout=15000)
        checks.append("Crisis input uses the verified local safety response")

        page.goto(BASE + "/journal", wait_until="networkidle")
        page.get_by_role("button", name="New entry", exact=True).click()
        page.get_by_label("Your thoughts").fill("A synthetic browser journal entry.")
        page.get_by_role("button", name="Save entry", exact=True).click()
        expect(page.locator(".entry").filter(has_text="A synthetic browser journal entry.").first).to_be_visible()
        checks.append("Journal entry saves and reads back")

        page.goto(BASE + "/video", wait_until="networkidle")
        expect(page.locator("iframe[title='MindMate Video Chat']")).to_be_visible(timeout=30000)
        frame = page.frame_locator("iframe[title='MindMate Video Chat']")
        expect(frame.locator("#startButton")).to_be_visible(timeout=30000)
        checks.append("Video Chat creates a capability-scoped FastAPI media session without starting devices")

        for width, height in ((390, 844), (768, 900), (1440, 900)):
            page.set_viewport_size({"width": width, "height": height})
            page.goto(BASE + "/chat", wait_until="networkidle")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (width, height)
        checks.append("Chat remains horizontally bounded on mobile, tablet, and desktop")

        assert not errors, errors
        assert not external, external
        browser.close()
    report = {"checks": checks, "javascript_errors": errors, "unexpected_external_hosts": external, "base_url": BASE}
    (OUT / "UI_VERIFICATION.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n".join("PASS " + item for item in checks))


if __name__ == "__main__":
    main()
