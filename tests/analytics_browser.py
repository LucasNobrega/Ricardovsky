"""CI browser checks against the web container. Only synthetic recording and experiment data."""
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

URL = "http://localhost:8000/analytics"
TYPES = ["serve", "forehand", "backhand", "forehand_slice", "backhand_slice", "unknown"]


def sample():
    videos = []
    for i in range(12):
        counts = {"serve": 6, "forehand": 14, "backhand": 8, "forehand_slice": 1, "backhand_slice": 2} if i < 10 else {}
        videos.append({"id": i + 1, "filename": f"Practice · Court {i + 1}.mp4", "camera": ["behind", "side", "court"][i % 3],
                       "player_id": (i % 4 + 1 if i < 9 else 5), "duration_s": 320, "hand": "left" if i % 4 == 0 else "right", "fps": 60,
                       "split": "train" if i < 9 else "validation", "reviewed": 180, "counts": counts,
                       "timed": 22 if counts else 0, "total": sum(counts.values()), "racket_frames": 16})
    parts = {role: {"videos": n, "players": {"train": 4, "validation": 1, "test": 2}[role], "reviewed": 180 * n} for role, n in [("train", 9), ("validation", 3), ("test", 3)]}
    scores = {"precision": 0.82, "recall": 0.78, "f1": 0.8, "joint_f1": 0.71, "matches": 54, "labels": 69, "predictions": 66,
              "matrix": [[(i + 1) * 2 if i == j else int(j == 1) for j in range(6)] for i in range(6)]}
    scores["videos"] = [{"name": "Court 10", "labels": 11, "matches": 8, "correct_type": 6,
                         "predictions": 13, "matrix": scores["matrix"], "all_matrix": [[3] * 6 for _ in TYPES]}]
    runs = [{"id": f"20261221T15000{i}Z-17aa7ec3", "status": "completed", "steps": 3000, "seed": 7, "cues": False,
             "speed": 8, "accuracy": 0.81 + i / 100, "train": 0.92, "frames": 1200, "comparison": "x" if i < 2 else "y",
             "scope": "validation", "events": {"hybrid": scores}, "f1": {t: 0.91 - j * 0.06 + (j % 3 - 1) * i / 100 for j, t in enumerate(TYPES)}} for i in range(3)]
    return {"state": "frozen", "videos": videos, "partitions": parts, "library": 15, "classes": TYPES, "runs": runs, "limit": 50}


def check(browser):
    page = browser.new_page(viewport={"width": 1366, "height": 950})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(URL)
    expect(page.locator("#no-data")).to_be_visible()
    payload = sample()
    payload["diagnostics"] = {"racket": {"state": "ready", "minimum": 100, "test_videos": 5,
                                         "counts": {"train": {"videos": 34, "frames": 556, "objects": 587},
                                                    "val": {"videos": 1, "frames": 16, "objects": 19}}}}
    payload["diagnostics"].update(groups={"train": 4, "validation": 1, "test": 2},
                                  coverage={"train": {"duration": 2880, "reviewed_videos": 9, "manual": 279},
                                            "validation": {"duration": 960, "reviewed_videos": 3, "manual": 31}})
    payload["videos"][0].update(viewpoint="front", recording="phone",
                                feedback=[{"action": "edit", "original": "serve", "revised": "backhand", "n": 2}])
    payload["diagnostics"]["failures"] = {"own": {"candidate": {"small": [2, 8]}}}
    line = {"name": ["behind", "forehand"], "videos": 3, "labels": 40, "detections": 38, "right": 20, "type": 6, "timing": 4, "missed": 10, "extra": 8,
            "merged": 5, "no_player": 0, "split": 3, "precision": .53, "recall": .5, "f1": .51, "confused": [["forehand", "backhand", 6]], "small": False}
    payload["stroke_failures"] = {"checked": "2026-12-23T12:00:00Z", "enough": 30, "total": line, "unchecked": ["Court 12"], "groups": {
        "video": [{**line, "name": ["Court 10"]}], "camera_type": [line, {**line, "name": [None, "serve"], "small": True}]}}
    page.route("**/api/analytics", lambda route: route.fulfill(json=payload))
    page.locator("#refresh").click()
    expect(page.locator("#split-alerts")).to_contain_text("19 of 100")
    expect(page.locator("#split-alerts")).to_contain_text("one independent group")
    expect(page.locator("#coverage-table")).to_contain_text("56.3%")
    expect(page.locator("#totals")).to_contain_text("310")
    expect(page.locator("#priorities")).to_contain_text("9 forehand slice labels")
    expect(page.locator("#feedback")).to_contain_text("Retyped")
    expect(page.locator("#failures")).to_contain_text("25%")
    page.select_option("#viewpoint", "front")
    expect(page.locator("#recordings tr")).to_have_count(1)
    page.select_option("#viewpoint", "")
    page.screenshot(path="analytics-preview/dataset.png", full_page=True)
    page.screenshot(path="analytics-preview/overview.png")
    page.locator("#next").click()
    expect(page.locator("#recordings tr")).to_have_count(2)
    page.select_option("#camera", "side")
    expect(page.locator("#recordings tr")).to_have_count(4)
    page.select_option("#partition", "train")
    expect(page.locator("#recordings tr")).to_have_count(3)
    page.set_viewport_size({"width": 375, "height": 800})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert page.locator(".review-table").evaluate("table => table.scrollWidth <= table.parentNode.clientWidth")
    page.screenshot(path="analytics-preview/mobile.png", full_page=True)
    page.locator("#show-runs").click()
    expect(page.locator("#failed tbody")).to_contain_text("Court 10")
    page.select_option("#failed-by", "camera_type")
    expect(page.locator("#failed tbody th")).to_have_text(["High baseline · Forehand", "Unspecified · Serve (too few)"])
    expect(page.locator("#failed tbody tr").first).to_contain_text("5 merged · 3 split")
    expect(page.locator("#failed tbody tr").first).to_contain_text("Forehand → Backhand 6")
    expect(page.locator("#failed-note")).to_contain_text("not checked: Court 12")
    page.select_option("#baseline", index=1)
    expect(page.locator("#frame-scores")).to_contain_text("Difference")
    expect(page.locator("#video-errors tbody td")).to_have_text(["11", "3", "5", "8", "2", "—", "—", "—", "—"])
    page.select_option("#matrix-video", "Court 10")
    expect(page.locator("#matrix tbody td").first).to_have_text("3")
    page.select_option("#matrix-scope", "matrix")
    expect(page.locator("#matrix tbody td").first).to_have_text("2")
    expect(page.locator("#matrix tbody tr")).to_have_count(6)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.set_viewport_size({"width": 1366, "height": 950})
    page.screenshot(path="analytics-preview/experiments.png", full_page=True)
    page.select_option("#baseline", index=2)
    expect(page.locator("#comparison-note")).to_contain_text("Differences are hidden")
    payload["runs"][0]["events"] = {}
    page.locator("#refresh").click()
    expect(page.locator("#matrix-note")).to_contain_text("no saved confusion matrix")
    assert not errors, errors


if __name__ == "__main__":
    Path("analytics-preview").mkdir(exist_ok=True)
    with sync_playwright() as tools:
        chrome = tools.chromium.launch(channel="chrome", headless=True)
        check(chrome)
        chrome.close()
