import sys, re
from pathlib import Path
from playwright.sync_api import sync_playwright
svg = Path(sys.argv[1]).resolve(); svgtxt = svg.read_text(encoding="utf-8")
m = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svgtxt); w, h = float(m[1]), float(m[2])
scale = 3600 / w
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge")
    pg = b.new_page(viewport={"width": int(w), "height": int(h)}, device_scale_factor=scale)
    pg.goto(svg.as_uri()); pg.wait_for_timeout(500)
    pg.screenshot(path=sys.argv[2], clip={"x": 0, "y": 0, "width": w, "height": h}); b.close()
print("png", int(w * scale), int(h * scale))
