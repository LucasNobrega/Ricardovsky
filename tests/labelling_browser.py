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


def racket_preview(page):
    # Ferrer frame 1094. Switching projection and camera must preserve the annotations.
    image = page.evaluate("document.createElement('canvas').toDataURL().split(',')[1]")
    points = [[1501.1, 472.4, 2], [1451.6, 550.6, 2], [1400.5, 631.4, 2],
              [1467.7, 438.2, 2], [1477, 585.4, 2]]
    obj = {"box": [1393, 430.7, 1508.6, 638.9], "points": points}
    label = {"status": "done", "source": "manual", "objects": [obj]}
    frame = {"video_id": 1, "filename": "test.mp4", "frame": 5, "fps": 24,
             "width": 1920, "height": 1080, "label": label, "guess": []}
    saved = []

    def save(route):
        saved.append(route.request.post_data_json)
        route.fulfill(status=204)

    page.route("**/api/labelling/racket/next*", lambda r: r.fulfill(json=frame))
    page.route("**/frames/5.jpg", lambda r: r.fulfill(body=b64decode(image), content_type="image/png"))
    page.route("**/api/labelling/racket/1/5", save)
    page.goto(BASE + "/training")
    expect(page.locator("#racket-fit")).to_contain_text("3D fit")
    previews = set()
    for mode in ["ellipse_2d", "projected_2d", "rigid_3d"]:
        page.select_option("#racket-renderer", mode)
        previews.add(page.locator("#frame").evaluate("el => el.toDataURL()"))
    assert len(previews) == 3
    with page.expect_response("**/api/labelling/racket/project") as response:
        page.fill("#racket-focal", "3800")
        page.locator("#racket-focal").blur()
    assert response.value.request.post_data_json["focal"] == 3800
    expect(page.locator("#racket-fit")).to_contain_text("3D fit")
    page.keyboard.press("n")
    expect(page.locator("#msg")).to_contain_text("Saved 1")
    assert saved == [label], saved


def racket_wrist(page):
    # Check the actual shaft endpoint for legacy files, left-handed players and missing joints.
    page.route("**/api/videos", lambda r: r.fulfill(json=[]))
    page.goto(BASE + "/label")
    endpoints = page.evaluate("""async () => {
        const { RacketLayer } = await import('/static/js/layers/objects.js');
        const kp = [[20, 10, 1], [20, 15, 1], [22, 21, 1], [15, 12, 1], [25, 12, 1]];
        const file = {id: 7, data: {width: 100, height: 100, racket: [{kp}]}, radius: () => 3};
        const pose = {width: 100, height: 100, smooth: [Array(17).fill(null)]};
        pose.smooth[0][9] = [80, 30];
        pose.smooth[0][10] = [20, 20];
        const video = {};
        const layer = new RacketLayer(file, {id: 7, pose, video: () => video});
        layer.canvas = document.createElement("canvas");
        layer.canvas.width = layer.canvas.height = 200;
        document.getElementById("racket-on").checked = true;
        const result = [];
        layer.g.lineTo = (x, y) => result.push([x, y]);
        layer.draw(0);
        file.data.racket[0].handle_estimate = [25, 22, 1];
        file.data.racket[0].inferred = true;
        video.hand = "left";
        layer.draw(0);
        const badge = document.getElementById("racket-estimate");
        if (badge.hidden) throw Error("Projection must be identified");
        file.data.racket[0].inferred = false;
        pose.smooth[0][9] = null;
        layer.draw(0);
        if (!badge.hidden) throw Error("Badge persisted after the gap");
        document.getElementById("raw-on").checked = true;
        file.data.raw = {racket: [[{kp, geometry: {issues: ["bent shaft"]}}, {kp}]],
                         ball: [[[9, 8, .8], [4, 5, .4]]]};
        const raw = [];
        layer.g.lineTo = (x, y) => raw.push([x, y]);
        layer.draw(0);
        if (!document.getElementById("racket-warning").textContent.includes("bent shaft"))
            throw Error("Geometry warning missing");
        const { BallLayer } = await import('/static/js/layers/objects.js');
        const ball = new BallLayer(file, {});
        ball.canvas = layer.canvas;
        file.data.ball = [[11, 10, null]];
        document.getElementById("ball-on").checked = true;
        const dots = [];
        ball.g.arc = (x, y) => dots.push([x, y]);
        ball.draw(0);
        return {result, raw, dots};
    }""")
    assert endpoints["raw"] == [[50, 24], [40, 30], [44, 42]] * 4
    assert endpoints["dots"] == [[18, 16], [8, 10]]
    endpoints = endpoints["result"]
    expected = [[44, 42], [50, 44], [50, 44]]
    assert endpoints == [p for p in expected for _ in range(2)], endpoints  # outline and shaft


def carry_racket(page):
    image = page.evaluate("document.createElement('canvas').toDataURL().split(',')[1]")
    saved = []
    points = [[30, 30, 2], [40, 40, 1], [50, 50, 2], [60, 60, 2], [70, 70, 2]]
    obj = {"box": [10, 10, 80, 80], "points": points}
    page.route("**/api/videos", lambda r: r.fulfill(json=[{"id": 1, "filename": "test.mp4", "exists": True, "fps": 30, "duration_s": 1}]))
    page.route("**/frames/*.jpg", lambda r: r.fulfill(body=b64decode(image), content_type="image/png"))

    def next_frame(route):
        n = int(route.request.url.split("pending_frame=")[1]) + 1 if "pending_frame=" in route.request.url else 1
        route.fulfill(json={"video_id": 1, "filename": "test.mp4", "frame": n, "fps": 30, "width": 100,
                            "height": 100, "label": None, "guess": [], "previous": [obj] if n == 1 else []})

    def save(route):
        saved.append(route.request.post_data_json)
        route.fulfill(status=204)

    page.route("**/api/labelling/racket/next*", next_frame)
    page.route("**/api/labelling/racket/1/*", save)
    page.route("**/api/labelling/racket/1/timeline", lambda r: r.fulfill(json={"0": "empty"}))
    page.goto(BASE + "/training?video=1")
    info = page.locator("#frame-info")
    expect(info).to_contain_text("copied from previous frame")

    def drag(x, y, dx, dy):
        rect = page.locator("#frame").bounding_box()  # each time: a click on a button can scroll the page

        def move(a, b):
            page.mouse.move(rect["x"] + a * rect["width"] / 100, rect["y"] + b * rect["height"] / 100)
        move(x, y)
        page.mouse.down()
        move(x + dx, y + dy)
        page.mouse.up()

    drag(20, 60, 5, 5)
    page.keyboard.press("n")
    expect(info).to_contain_text("frame 2")
    expect(info).to_contain_text("copied from previous frame")
    moved = [[x + 5, y + 5, v] for x, y, v in points]
    assert saved[0]["objects"] == [{"box": [15, 15, 85, 85], "points": moved}]
    drag(45, 45, 3, -4)

    def review(route):
        assert route.request.method == "GET"
        n = int(route.request.url.split("/")[-1])
        route.fulfill(json={"video_id": 1, "filename": "test.mp4", "frame": n, "fps": 30, "width": 100,
                            "height": 100, "label": saved[0] if n == 1 else None, "guess": []})

    page.route("**/api/labelling/racket/1/1", review)
    page.route("**/api/labelling/racket/1/2", review, times=1)
    page.keyboard.press("ArrowLeft")
    expect(info).to_contain_text("frame 1")
    expect(info).to_contain_text("already labelled")
    expect(page.locator("#frame-progress")).to_contain_text("1 draft")
    page.locator("#forward").click()
    expect(info).to_contain_text("draft")
    assert len(saved) == 1
    page.keyboard.press("n")
    expect(info).to_contain_text("frame 3")
    moved[1] = [44.5, 44.5, 1]  # the hidden base slides on the diagonal axis
    assert saved[1]["objects"] == [{"box": [15, 15, 85, 85], "points": moved}]
    page.keyboard.press("s")
    expect(info).to_contain_text("frame 4")
    for status in ["2 labelled", "1 empty", "1 skipped", "0 draft", "26 unreviewed"]:
        expect(page.locator("#frame-progress")).to_contain_text(status)
    expect(page.locator("#point-tools")).to_be_empty()

    drag(50, 10, 0, 80)
    expect(page.locator("#place-hint")).to_contain_text("snaps")
    drag(65, 50, 0, 0)
    expect(page.locator("#place-hint")).to_contain_text("head left")
    drag(30, 30, 40, 0)
    page.keyboard.press("z")
    expect(page.locator("#place-hint")).to_contain_text("head left")
    drag(30, 30, 40, 0)
    page.keyboard.press("n")
    expect(info).to_contain_text("frame 5")
    assert saved[-1]["objects"][0]["points"] == [
        [50, 10, 2], [50, 50, 2], [50, 90, 2], [30, 30, 2], [70, 30, 2]]
    drag(50, 90, 40, -40)
    page.keyboard.press("n")
    expect(info).to_contain_text("frame 6")
    assert saved[-1]["objects"][0]["points"] == [
        [50, 10, 2], [70, 30, 2], [90, 50, 2], [50, 30, 2], [70, 10, 2]]
    # The edge cuts the racket: O makes room, the tip goes above the picture, the box stays in it.
    page.keyboard.press("o")
    expect(page.locator("#outside")).to_be_checked()
    rect = page.locator("#frame").bounding_box()

    def at(x, y):  # 25 px of room on each side of the 100 px frame
        page.mouse.move(rect["x"] + (x + 25) * rect["width"] / 150, rect["y"] + (y + 25) * rect["height"] / 150)

    page.keyboard.press("Delete")
    at(50, -20)
    page.mouse.down()
    at(50, 60)
    page.mouse.up()
    expect(page.locator("#point-tools")).to_contain_text("outside")
    page.keyboard.press("o")  # refused while a point is out there
    expect(page.locator("#outside")).to_be_checked()
    page.keyboard.press("n")
    expect(info).to_contain_text("frame 7")
    [cut] = saved[-1]["objects"]
    assert [round(v) for v in cut["points"][0]] == [50, -20, 0] and cut["points"][2][2] == 2, cut
    assert cut["box"][1] == 0 and cut["box"][3] < 70, cut
    n = len(saved)
    page.keyboard.press("Delete")  # the copy of the previous frame's racket
    page.keyboard.press("n")  # nothing boxed: only 0 says there is no racket
    expect(page.locator("#msg")).to_contain_text("Nothing is boxed")
    expect(info).to_contain_text("frame 7")
    assert len(saved) == n
    page.keyboard.press("0")
    expect(info).to_contain_text("frame 8")
    assert saved[-1]["status"] == "done" and saved[-1]["objects"] == []


def review(page):
    """The review queue (TLD-0039), by keyboard alone: accept, reject, retype, refuse bad marks, skip, undo."""
    def value(kind, start, contact):
        return {"type": kind, "start_s": start, "contact_s": contact, "end_s": start + 1}

    def card(kind, detected, label):
        return {"kind": kind, "video_id": 1, "filename": "test.mp4", "detected": detected and {"id": 1, "score": .8, **detected},
                "label": label and {"id": 2, "score": None, **label}}

    cards = [card("extra", value("forehand", 1, 1.5), None), card("type", value("serve", 3, 3.5), value("backhand", 3, 3.5)),
             card("timing", value("serve", 5, 5.5), value("serve", 5.2, 5.6)), card("missed", None, value("serve", 7, 7.5))]
    saved, undone = [], []
    page.route("**/api/videos", lambda r: r.fulfill(json=[
        {"filename": "test.mp4", "id": 1, "exists": True, "fps": 30, "duration_s": 10, "picks": {"near": [], "far": []}}]))
    page.route("**/api/videos/1/pose", lambda r: r.fulfill(status=404, json={"detail": "none"}))
    page.route("**/api/review", lambda r: r.fulfill(json={"checked": "2026-12-23T10:00:00Z", "answered": {},
                                                          "cards": cards[len(saved):] if saved else cards}))

    def answer(route):
        saved.append(route.request.post_data_json)
        route.fulfill(status=201, json={"id": len(saved)})

    def undo(route):
        undone.append(route.request.url.split("/")[-1])
        saved.pop()
        route.fulfill(status=204)

    page.route("**/api/review/answers", answer)
    page.route("**/api/review/answers/*", undo)
    page.add_init_script("""
        Object.defineProperty(HTMLMediaElement.prototype, 'src', {set() {}});
        Object.defineProperty(HTMLMediaElement.prototype, 'currentTime', {value: 1, writable: true});
    """)
    page.goto(BASE + "/review")
    question = page.locator("#question")
    expect(question).to_have_text("Is this a forehand?")
    page.keyboard.press("x")
    expect(question).to_have_text("Which timing is right?")
    assert saved[-1]["kind"] == "extra" and saved[-1]["value"] is None
    page.keyboard.press("z")
    expect(question).to_have_text("Is this a forehand?")
    assert undone == ["1"]
    page.keyboard.press("s")  # skipped: the last one now
    expect(question).to_have_text("Which timing is right?")
    page.evaluate("document.querySelector('#video').currentTime = 9")
    page.keyboard.press("q")
    page.keyboard.press("Enter")
    expect(page.locator("#msg")).to_contain_text("end must be after the start")
    assert not saved
    page.evaluate("document.querySelector('#video').currentTime = 5.1")
    page.keyboard.press("q")
    page.keyboard.press("1")
    page.keyboard.press("Enter")
    expect(question).to_have_text("Which type is it?")
    assert saved[-1]["value"] == {"type": "serve", "start_s": 153 / 30, "contact_s": 5.5, "end_s": 6}
    page.keyboard.press("3")
    expect(question).to_have_text("Is this serve label right?")
    assert saved[-1]["value"]["type"] == "backhand"
    page.keyboard.press("Enter")
    expect(question).to_have_text("Is this a forehand?")
    page.keyboard.press("Enter")
    expect(page.locator("#viewer-msg")).to_have_text("All reviewed.")
    assert [x["kind"] for x in saved] == ["timing", "type", "missed", "extra"] and saved[-1]["value"] == value("forehand", 1, 1.5)


if __name__ == "__main__":
    with sync_playwright() as tools:
        browser = tools.chromium.launch(channel="chrome", headless=True)
        for check in [shortcuts, racket, carry_racket, racket_wrist, racket_preview, review]:
            tab = browser.new_page()
            errors = []
            tab.on("pageerror", lambda error, log=errors: log.append(str(error)))
            check(tab)
            assert not errors, errors
            tab.close()
        browser.close()
