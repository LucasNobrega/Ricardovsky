"""Browser checks with a synthetic player clock and a canvas image. No real labels or video files."""
from base64 import b64decode

from playwright.sync_api import expect, sync_playwright

BASE = "http://localhost:8000"


def shortcuts(page):
    page.route("**/api/videos", lambda r: r.fulfill(json=[
        {"filename": "test.mp4", "id": 1, "exists": True, "fps": 30, "duration_s": 10,
         "picks": {"near": [], "far": []}}
    ]))
    page.route("**/api/videos/1/stroke-sets", lambda r: r.fulfill(json=[]))
    page.add_init_script("""
        Object.defineProperty(HTMLMediaElement.prototype, 'src', {set() {}});
        Object.defineProperty(HTMLMediaElement.prototype, 'currentTime', {value: 1, writable: true});
    """)
    page.goto(BASE + "/label?video=1")
    page.get_by_text("Keyboard shortcuts · Edit").click()
    page.locator("#binding-mark-start").select_option("n")
    page.locator("#key-save").click()
    expect(page.locator("#key-status")).to_contain_text("assigned to both")
    expect(page.locator("#mark-start")).to_have_attribute("aria-keyshortcuts", "Q")
    page.locator("#binding-mark-start").select_option("g")
    page.locator("#binding-hold-forehand").select_option("g")
    page.locator("#key-save").click()
    page.reload()
    expect(page.locator("#mark-start")).to_contain_text("(G)")
    expect(page.locator("#stroke-ui")).to_be_visible()
    saved = {"state": "staged", "version": "v1", "reviewed": []}

    def review(route):
        if route.request.method == "PUT":
            saved.update(route.request.post_data_json)
        route.fulfill(json=saved)

    page.route("**/api/videos/1/reviewed", review)
    page.locator("#coverage summary").click()
    page.locator("#review-in").click()
    page.locator("#review-end").fill("4")
    page.locator("#review-add").click()
    expect(page.locator("#coverage-total")).to_contain_text("3s")
    page.locator("#review-list").get_by_text("Remove").click()
    expect(page.locator("#review-list")).to_be_empty()
    assert saved["reviewed"] == []
    page.keyboard.press("q")
    jump = page.locator('.jump[data-mark="start"]')
    expect(jump).to_be_disabled()
    page.keyboard.press("g")
    expect(jump).to_be_enabled()
    page.keyboard.press("l")
    page.keyboard.down("g")
    expect(page.locator("#live-band")).to_have_js_property("hidden", False)
    page.keyboard.up("g")
    expect(page.locator("#live-band")).to_have_js_property("hidden", True)
    page.get_by_text("Keyboard shortcuts · Edit").click()
    page.locator("#key-reset").click()
    page.locator("#key-save").click()
    expect(page.locator("#mark-start")).to_contain_text("(Q)")


def racket(page):
    image = page.evaluate("document.createElement('canvas').toDataURL().split(',')[1]")
    box = [15, 15, 85, 85]
    frame = {"video_id": 1, "filename": "test.mp4", "frame": 5, "fps": 30, "width": 100, "height": 100,
             "label": None, "guess": [{"box": box, "points": [[50, 50, 2], [50, 65, 2], None, None, None]}]}
    saved = []
    page.route("**/api/labelling/racket/next*", lambda r: r.fulfill(json=frame))
    page.route("**/frames/5.jpg", lambda r: r.fulfill(body=b64decode(image), content_type="image/png"))

    def save(route):
        saved.append(route.request.post_data_json)
        route.fulfill(status=204)

    page.route("**/api/labelling/racket/1/5", save)
    page.goto(BASE + "/training")
    expect(page.locator("#frame-info")).to_contain_text("test.mp4")
    canvas = page.locator("#frame")
    canvas.click(button="right", position={"x": 2, "y": 2})
    expect(page.locator("#point-tools")).to_be_empty()
    canvas.click(button="right")
    expect(page.get_by_label("Place head tip", exact=True)).to_be_visible()
    page.keyboard.press("z")
    page.keyboard.press("n")
    expect(page.locator("#msg")).to_contain_text("guess unchanged")
    canvas.click(button="right")
    page.get_by_label("Hide head base", exact=True).click()
    page.keyboard.press("n")
    expect(page.locator("#msg")).to_contain_text("Saved 1")
    assert saved == [{"status": "done", "source": "manual",
                      "objects": [{"box": box, "points": [None, [50, 65, 1], None, None, None]}]}]
    canvas.click()  # the next frame: select the racket, then middle-click places the handle as hidden
    page.keyboard.press("3")
    canvas.click(button="middle", position={"x": 20, "y": 20})
    page.keyboard.press("n")
    expect(page.locator("#msg")).to_contain_text("Saved 1")
    assert saved[1]["objects"][0]["points"][2][2] == 1, saved[1]
    page.route("**/api/labelling/racket/next?mode=active*", lambda r: r.fulfill(json={**frame, "reason": "Keypoint uncertainty 93%"}))
    page.select_option("#mode", "active")
    expect(page.locator("#frame-info")).to_contain_text("Keypoint uncertainty 93%")


if __name__ == "__main__":
    with sync_playwright() as tools:
        browser = tools.chromium.launch(channel="chrome", headless=True)
        for check in [shortcuts, racket]:
            tab = browser.new_page()
            errors = []
            tab.on("pageerror", lambda error, log=errors: log.append(str(error)))
            check(tab)
            assert not errors, errors
            tab.close()
        browser.close()
