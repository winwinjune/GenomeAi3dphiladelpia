"""Capture the verdict + bar part of the new result card for the panel (normal and suspected)."""
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright
OUT = Path(__file__).parent / "panel_1205"
IMGS = {"normal": r"C:\Users\sdfg0\Documents\Codex\2026-11-04\rmw\outputs\source_matched_controls_v13\grayscale_candidate\Wellcome_zd7rdetc_via_NHS_normal.jpg",
        "suspect": r"C:\chromosome_ai\philadelphia_data\reference_images\T922_CML.jpg"}
W = int(sys.argv[1]) if len(sys.argv) > 1 else 820
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True, args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    for name, img in IMGS.items():
        page = b.new_page(viewport={"width": W, "height": 900}, device_scale_factor=3, color_scheme="light")
        page.goto("http://127.0.0.1:8766/", wait_until="networkidle")
        page.set_input_files("#sc-file", img)
        page.select_option("#sc-layout", index=1)
        page.click("#sc-detect")
        page.wait_for_function("!document.querySelector('#sc-confirm-boxes').disabled", timeout=180000)
        page.click("#sc-confirm-boxes")
        page.wait_for_function("!document.querySelector('#sc-confirm-masks').disabled", timeout=180000)
        page.click("#sc-confirm-masks")
        page.wait_for_selector("#sc-ph:not([hidden])", timeout=180000)
        page.wait_for_timeout(1500)
        r = page.evaluate("""() => { const c = document.querySelector('#sc-ph').getBoundingClientRect();
            const e = document.querySelector('#sc-ph .sc-bar-ends').getBoundingClientRect();
            return [c.left + scrollX, c.top + scrollY, c.width, e.bottom - c.top + 14,
                    document.querySelector('#sc-ph strong').textContent]; }""")
        page.screenshot(path=OUT / f"ui_{name}.png", full_page=True, clip={"x": r[0], "y": r[1], "width": r[2], "height": r[3]})
        print(name, r[4], round(r[2]), round(r[3]), round(r[2] / r[3], 2))
        page.close()
    b.close()
