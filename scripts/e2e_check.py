"""End-to-end check of the static (Pyodide) dashboard in real Chrome via Playwright.

    python scripts/e2e_check.py https://<user>.github.io/groundtruth/ [--shots DIR]

Requires `pip install playwright` and an installed Google Chrome (channel="chrome").
Fails (exit 1) on any console error, uncaught page error, failed request or HTTP >= 400.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from urllib.parse import quote

from playwright.sync_api import Page, expect, sync_playwright

BOOT_TIMEOUT = 180_000
RECORDED = json.loads((Path(__file__).resolve().parent.parent / "evals/results/scorecard.json")
                      .read_text(encoding="utf-8"))["results_sha256"]


class Recorder:
    def __init__(self):
        self.errors: list[str] = []

    def attach(self, page: Page, tag: str) -> None:
        page.on("console", lambda m: m.type == "error" and self.errors.append(f"[{tag}] console: {m.text}"))
        page.on("pageerror", lambda e: self.errors.append(f"[{tag}] pageerror: {e}"))
        page.on("requestfailed", lambda r: self.errors.append(f"[{tag}] requestfailed: {r.url} {r.failure}"))
        page.on("response", lambda r: r.status >= 400 and self.errors.append(f"[{tag}] HTTP {r.status}: {r.url}"))


def wait_ready(page: Page) -> float:
    t0 = time.perf_counter()
    expect(page.locator('#bootsteps li[data-k="ready"]')).to_have_class("done", timeout=BOOT_TIMEOUT)
    expect(page.locator("#boot")).to_be_hidden(timeout=10_000)
    return time.perf_counter() - t0


def no_horizontal_overflow(page: Page, label: str, width: int, results: dict) -> None:
    sw = page.evaluate("document.documentElement.scrollWidth")
    results.setdefault("mobile_scroll_width", {})[label] = sw
    assert sw <= width, f"{label}: page is {sw}px wide at a {width}px viewport"


def run(url: str, shots: Path) -> dict:
    shots.mkdir(parents=True, exist_ok=True)
    rec, out = Recorder(), {"url": url}
    doc_q = "What temperature does the Ardent kiln fire at?"
    trace_q = "How thick is Tethra's ice shell?"
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        ctx = browser.new_context(viewport={"width": 1440, "height": 950})
        page = ctx.new_page()
        rec.attach(page, "desktop")
        page.goto(url, wait_until="load")
        out["first_load_seconds"] = round(wait_ready(page), 1)
        expect(page.locator("#staticbanner")).to_be_visible()

        # Overview (scorecard) and charts (ablation)
        page.click('nav button[data-view="scorecard"]')
        expect(page.locator("#kpis .kpi")).to_have_count(6)
        out["scorecard_correctness"] = page.locator("#kpis .kpi .v").first.inner_text()
        page.click('nav button[data-view="ablation"]')
        expect(page.locator("#chart .dot")).to_have_count(6)
        page.click('#regimeseg button[data-r="stress_top1"]')
        expect(page.locator("#chart .dot")).to_have_count(4)
        page.screenshot(path=str(shots / "ablation.png"))

        # Ask a question; click a citation; the exact supporting text is highlighted
        page.click('nav button[data-view="ask"]')
        page.fill("#q", "How many voting replicas can a HelixDB 3.x cluster have?")
        page.click("#askbtn")
        expect(page.locator("#answertext")).to_contain_text("7 voting replicas")
        page.locator(".cite").first.click()
        expect(page.locator("#evidence mark")).to_contain_text("7 voting replicas")
        # Refusal state
        page.locator(".chip", has_text="parental leave").click()
        expect(page.locator(".refusal")).to_contain_text("Not in the documents")
        page.screenshot(path=str(shots / "refusal.png"))

        # Run the golden set live in the browser
        page.click('nav button[data-view="scorecard"]')
        page.click("#runeval")
        expect(page.locator("#evalmsg")).to_contain_text("identical to", timeout=180_000)
        out["live_eval"] = page.locator("#evalmsg").inner_text()
        expect(page.locator("#runs tbody tr")).to_have_count(1)

        # Add a document, ask about it
        page.click('nav button[data-view="corpus"]')
        page.fill("#doctitle", "Ardent Kiln Manual")
        page.fill("#doctext", "## Firing\nThe Ardent kiln fires at 1240 degrees Celsius for stoneware.")
        page.click('#addform button[type="submit"]')
        expect(page.locator("#addmsg")).to_contain_text("Added user/ardent-kiln-manual")

        # Reload via a shared trace link: the trace replays, and data persisted in IndexedDB
        page.goto(url.rstrip("/") + "/#ask?q=" + quote(trace_q), wait_until="load")
        page.reload(wait_until="load")
        wait_ready(page)
        expect(page.locator(".conflict")).to_contain_text("The sources disagree")
        expect(page.locator("#answertext")).to_contain_text("24 km")
        page.screenshot(path=str(shots / "replayed-trace.png"))
        page.click('nav button[data-view="scorecard"]')
        expect(page.locator("#runs tbody tr")).to_have_count(1)
        page.click('nav button[data-view="corpus"]')
        expect(page.locator("#docs")).to_contain_text("Ardent Kiln Manual")
        page.click('nav button[data-view="ask"]')
        page.fill("#q", doc_q)
        page.click("#askbtn")
        expect(page.locator("#answertext")).to_contain_text("1240 degrees")
        out["persisted_after_reload"] = True

        # Mobile width
        m = browser.new_context(viewport={"width": 375, "height": 812}, is_mobile=True, has_touch=True)
        mp = m.new_page()
        rec.attach(mp, "mobile")
        mp.goto(url, wait_until="load")
        wait_ready(mp)
        mp.fill("#q", trace_q)
        mp.click("#askbtn")
        expect(mp.locator("#answertext")).to_contain_text("24 km")
        no_horizontal_overflow(mp, "ask", 375, out)
        mp.screenshot(path=str(shots / "mobile-ask.png"), full_page=True)
        for view in ("scorecard", "ablation", "corpus"):
            mp.click(f'nav button[data-view="{view}"]')
            mp.wait_for_timeout(300)
            no_horizontal_overflow(mp, view, 375, out)
        mp.screenshot(path=str(shots / "mobile-corpus.png"))
        m.close()

        # Reset demo data (leaves the browser profile clean)
        page.click('nav button[data-view="corpus"]')
        page.click("#resetbtn")
        expect(page.locator("#resetmsg")).to_contain_text("Removed 1 document")
        expect(page.locator("#docs")).not_to_contain_text("Ardent Kiln Manual")
        ctx.close()
        browser.close()
    out["recorded_sha256"] = RECORDED
    out["errors"] = rec.errors
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--shots", default="e2e-shots")
    args = ap.parse_args()
    result = run(args.url, Path(args.shots))
    print(json.dumps(result, indent=2))
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
