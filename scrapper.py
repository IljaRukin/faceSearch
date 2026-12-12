import logging
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright
import re
from urllib.parse import urlparse, unquote
from pathvalidate import sanitize_filename

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("scraper")

POLL_MS = 1000
STALL_LIMIT = 5
SETTLE_STABLE_ROUNDS = 10
SETTLE_MAX_ROUNDS = 30
MAX_ITERATIONS = 10000
MIN_IMAGE_SIZE = 5000
IMAGE_TYPES = ["png","jpg","webp","gif","avif"]

def extractName(url: str) -> str:
    #extractName.COUNTER += 1
    path = unquote(urlparse(url).path)
    name = path.rsplit("/", 1)[-1] or "image"
    name = re.sub(r"[^\w.\-]+", "_", name)[:200]
    dotPos = name.rfind(".")
    #name = name[:dotPos] + str(COUNTER) + name[dotPos:]
    return sanitize_filename(name)

def scrapePage(url: str, out_dir: Path):
    log.info("Starting scrape for URL: %s", url)
    found = set()
    saved = set()

    def on_response(response):
        try:
            name = extractName(response.url)
        except Exception as ex:
            log.info("could not extract name for %s: %s", response.url, ex)
            return
        content_type = (response.headers.get("content-type") or "").lower()
        is_image = content_type.startswith("image/") or name.lower().rsplit(".", 1)[-1] in IMAGE_TYPES
        if not is_image:
            log.info("skipping non-image: %s (%s)", response.url, content_type)
            return

        try:
            body = response.body()
        except Exception as ex:
            log.info("could not read response body for %s: %s", response.url, ex)
            return

        path = out_dir / name
        log.info("response.url:%s", response.url)
        log.info("name:%s", name)
        log.info("path:%s", path)
        log.info("content-type:%s", content_type)

        if response.url not in found:
            log.info("found new image: %s", path)
            found.add(response.url)
        if len(body) < MIN_IMAGE_SIZE:
            log.info("image too small: %d", len(body))
        elif path.exists():
            log.info("image already downloaded: %s", path)
        else:
            log.info("downloading image: %s (%d)", path, len(body))
            saved.add(response.url)
            path.write_bytes(body)
            log.info("Saved image #%d: %s (%d bytes)", len(saved), path.name, len(body))

    with sync_playwright() as p:
        log.info("Launching headless Chromium")
        browser = p.chromium.launch()
        page = browser.new_page()
        page.on("response", on_response)
        log.info("Response listener attached")

        log.info("Navigating to page")
        page.goto(url, wait_until="domcontentloaded")
        log.info("Initial page load complete")

        log.info("Waiting for page to settle before scrolling")
        vh = page.evaluate("window.innerHeight")
        prev_h = -1
        stable = 0
        for _ in range(SETTLE_MAX_ROUNDS):
            page.wait_for_timeout(POLL_MS)
            h = page.evaluate(
                "Math.max(document.body.scrollHeight, document.body.offsetHeight, document.documentElement.scrollHeight, document.documentElement.offsetHeight)"
            )
            if h > vh:
                log.info("Page content rendered (scrollHeight %d > viewport %d)", h, vh)
                break
            if h == prev_h:
                stable += 1
            else:
                stable = 0
            prev_h = h
            if stable >= SETTLE_STABLE_ROUNDS:
                log.info("Page height stable at %d, starting scroll", h)
                break

        prev_h = page.evaluate(
            "Math.max(document.body.scrollHeight, document.documentElement.scrollHeight)"
        )
        stall = 0
        iterations = 0

        while True:
            page.evaluate("window.scrollBy(0, window.innerHeight)")
            log.info("Scrolled by one viewport height, waiting %d ms", POLL_MS)
            page.wait_for_timeout(POLL_MS)
            state = page.evaluate(
                """() => {
                    const body = document.body;
                    const html = document.documentElement;
                    return {
                        height: Math.max(body.scrollHeight, body.offsetHeight, html.scrollHeight, html.offsetHeight),
                        y: window.scrollY || window.pageYOffset || 0,
                        vh: window.innerHeight,
                    };
                }"""
            )
            h = state["height"]
            y = state["y"]
            vh = state["vh"]
            at_bottom = y + vh >= h - 1
            log.info("scrollHeight %d -> %d, scrollY=%d, atBottom=%s", prev_h, h, y, at_bottom)
            if not at_bottom:
                stall = 0
            elif h == prev_h:
                stall += 1
                log.info("At bottom, no height growth. stall=%d/%d", stall, STALL_LIMIT)
            else:
                if stall:
                    log.info("Height grew again, resetting stall counter")
                stall = 0
            prev_h = h
            iterations += 1
            if at_bottom and stall >= STALL_LIMIT:
                break
            if iterations >= MAX_ITERATIONS:
                log.warning("Reached iteration limit %d, stopping", MAX_ITERATIONS)
                break

        log.info("Closing browser")
        browser.close()
        log.info("Done. Total images saved: %d out of found: %d", len(saved), len(found))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("source missing")
    elif len(sys.argv) < 3:
        print("destination missing")
    else:
        source = sys.argv[1]
        destination = sys.argv[2]
        out_dir = Path(destination)
        out_dir.mkdir(exist_ok=True)
        log.info("Source url: %s", source)
        log.info("Output directory: %s", out_dir)
        log.info("Poll interval: %s ms, stall limit: %s rounds", POLL_MS, STALL_LIMIT)
        #extractName.COUNTER = 0
        scrapePage(source, out_dir)
