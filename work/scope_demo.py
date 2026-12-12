"""SCOPE 자동 시연: 보이는 Edge 창에서 사이트를 천천히 순서대로 조작한다.

사용: python scope_demo.py [속도배율]   (기본 1.0, 2.0이면 두 배 느리게)
사이트 서버(127.0.0.1:8765)가 먼저 켜져 있어야 한다. 창을 닫거나 Ctrl+C로 멈춘다.
"""
import os
import sys
from playwright.sync_api import sync_playwright

URL = os.environ.get("SCOPE_DEMO_URL", "http://127.0.0.1:8765/")
SPEED = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
TEST = os.environ.get("SCOPE_DEMO_TEST") == "1"  # 숨은 창으로 빠르게 점검
CASES = [
    ("양성 예시 핵형도 (학습에 쓴 참조 사진)", r"C:\chromosome_ai\philadelphia_data\reference_images\T922_CML.jpg", "karyogram"),
    ("정상 핵형도 (Wellcome Collection, CC BY 4.0)",
     r"C:\Users\sdfg0\Documents\Codex\2026-11-04\rmw\outputs\source_matched_controls_v13\grayscale_candidate\Wellcome_zd7rdetc_via_NHS_normal.jpg",
     "karyogram"),
    ("중기세포 사진 (가상 t(9;22), 탐색 단계)",
     r"C:\Users\sdfg0\Documents\Codex\2026-11-04\rmw\work\tvg_synth_data\test\1054072_t922_0.png", "metaphase"),
]

CAPTION_JS = """(t) => {
  let d = document.getElementById('demo-caption');
  if (!d) { d = document.createElement('div'); d.id = 'demo-caption';
    d.style.cssText = 'position:fixed;left:50%;bottom:28px;transform:translateX(-50%);z-index:99999;'
      + 'background:rgba(10,20,40,.88);color:#fff;font:600 22px/1.4 "Malgun Gothic",sans-serif;'
      + 'padding:12px 26px;border-radius:12px;border:1px solid #5ad;box-shadow:0 6px 24px rgba(0,0,0,.4);'
      + 'pointer-events:none;max-width:90vw;text-align:center;transition:opacity .4s';
    document.body.appendChild(d); }
  d.textContent = t; d.style.opacity = t ? 1 : 0;
}"""


def pause(page, sec):
    page.wait_for_timeout(int(sec * 1000 * SPEED))


def say(page, text, sec=2.5):
    page.evaluate(CAPTION_JS, text)
    pause(page, sec)


def glide_to(page, selector, sec=1.2):
    page.locator(selector).scroll_into_view_if_needed()
    page.evaluate("(s) => document.querySelector(s).scrollIntoView({behavior:'smooth', block:'center'})", selector)
    pause(page, sec)


def rotate_3d(page):
    box = page.locator("#k3-canvas").bounding_box()
    if not box:
        return
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(cx, cy)
    page.mouse.down()
    for i in range(60):
        page.mouse.move(cx + 3 * i, cy + i * 0.6)
        page.wait_for_timeout(int(25 * SPEED))
    for i in range(60, -40, -1):
        page.mouse.move(cx + 3 * i, cy + i * 0.6)
        page.wait_for_timeout(int(25 * SPEED))
    page.mouse.up()


def run_case(page, n, title, img, layout):
    page.goto(URL, wait_until="networkidle")
    say(page, f"시연 {n}/{len(CASES)} · {title}", 3)
    glide_to(page, "#sc-file")
    say(page, "1. 사진을 올리고 사진 종류를 고릅니다")
    page.set_input_files("#sc-file", img)
    page.select_option("#sc-layout", layout)
    pause(page, 1.5)
    say(page, "2. AI가 9번·22번 염색체를 찾습니다", 1.5)
    page.click("#sc-detect")
    page.wait_for_function("!document.querySelector('#sc-confirm-boxes').disabled", timeout=180000)
    pause(page, 1)
    if page.locator("#k3-canvas").is_visible():
        glide_to(page, "#k3-canvas")
        say(page, "사진의 윤곽과 밝기로 만든 3D 핵형도입니다 (두께는 시각화)", 2)
        rotate_3d(page)
        pause(page, 1.5)
    glide_to(page, "#sc-confirm-boxes")
    say(page, "3. 찾은 위치를 확인합니다. 틀리면 사용자가 고칠 수 있습니다", 3)
    page.click("#sc-confirm-boxes")
    page.wait_for_function("!document.querySelector('#sc-confirm-masks').disabled", timeout=180000)
    glide_to(page, "#sc-masks", 1.5)
    say(page, "4. 염색체 윤곽을 확인합니다. 붓으로 고칠 수도 있습니다", 3)
    glide_to(page, "#sc-confirm-masks", 1)
    page.click("#sc-confirm-masks")
    page.wait_for_selector("#sc-ph:not([hidden])", timeout=180000)
    pause(page, 1)
    glide_to(page, "#sc-ph", 1.5)
    verdict = page.locator("#sc-ph strong").first.text_content() or ""
    print(n, title, "->", verdict.strip(), flush=True)
    say(page, f"5. 판정 결과: {verdict.strip()}  ·  막대 가운데가 기준선입니다", 4.5)
    det = page.locator("#sc-ph details").first
    if det.count():
        det.locator("summary").click()
        say(page, "자세히 보기: 점수 · 기준 -2.90 · 차이 (점수는 확률이 아닙니다)", 4.5)
    say(page, "", 1.5)


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=TEST, args=["--start-maximized"])
        ctx = browser.new_context(viewport={"width": 1400, "height": 900}) if TEST else browser.new_context(no_viewport=True)
        page = ctx.new_page()
        for n, (title, img, layout) in enumerate(CASES, 1):
            run_case(page, n, title, img, layout)
        say(page, "시연 끝 · 연구·교육용 시제품이며 진단 도구가 아닙니다", 6)
        print("demo finished; close the window to exit", flush=True)
        if TEST:
            browser.close()
            return
        try:
            page.wait_for_event("close", timeout=0)
        except Exception:
            pass
        browser.close()


if __name__ == "__main__":
    main()
