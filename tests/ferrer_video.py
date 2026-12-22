"""Optional full detector regression using the original library clip. No writes to library results."""
import json

from ricardovsky.app import App

NAME = "D-Ferrer-Backhand-in-Slow-Motion_001_1080p.mp4"


def main():
    app = App.get()
    video = app.data.video_path(NAME)
    pose = json.loads(app.data.pose_path(NAME).read_text())
    with app.db.session(read_only=True) as db:
        shots = db.court.shots_of(NAME)
    step = app.steps()["objects"]
    step.motion = True  # original regression checks the motion-assisted pipeline
    ball = step.ball_track(video, shots, pose["smooth"], lambda _: None)
    track = ball["track"]
    count = sum(p is not None for p in track[100:185])
    print("Ball coverage", count, "/ 85. Events", ball["events"])
    assert count >= 65
    assert track[162] and abs(track[162][0]-1293) < 25 and abs(track[162][1]-441) < 25
    assert all(p is None for p in track[200:]), "a moving accessory was mistaken for the ball"
    rackets = step.racket["detector"]
    weights = rackets.weights(app.data.models)
    fitted = step.rackets(video, weights, pose["smooth"], "right", ball, ball["cuts"], lambda _: None)
    objects = step.document(NAME, ball, fitted, weights)
    for method in ("rules", "fusion"):
        spotter = app.engines("strokes", spotter=method)["spotter"]
        rows = spotter.detect(dict(pose, viewpoint="front"), "right", objects)
        print(method, rows)
        assert len(rows) == 1 and rows[0]["type"] == "backhand"
        assert abs(rows[0]["contact_s"] * pose["fps"] - 162) <= 3


def export_fixture(path):
    """Store numerical input features only. No source images or model weights."""
    import cv2
    import numpy as np

    app = App.get()
    p = json.loads(app.data.pose_path(NAME).read_text())
    objects = json.loads(app.data.objects_path(NAME).read_text())
    joints = np.full((266, 17, 2), np.nan, np.float32)
    heads = np.full((266, 5, 3), np.nan, np.float32)
    for i, (points, r) in enumerate(zip(p["smooth"], objects["racket"])):
        for j in (5, 6, 9, 10, 11, 12, 15, 16):
            if points[j]:
                joints[i, j] = points[j]
        if r and not r.get("tracked") and not r.get("inferred"):
            heads[i] = r["kp"]
    cap = cv2.VideoCapture(str(app.data.video_path(NAME)))
    masks = []
    while (frame := cap.read()[1]) is not None:
        hsv = cv2.cvtColor(cv2.resize(frame, (512, 288)), cv2.COLOR_BGR2HSV)
        masks.append(np.packbits(cv2.inRange(hsv, (25, 75, 85), (48, 255, 255))))
    cap.release()
    np.savez_compressed(path, masks=masks, joints=joints, heads=heads)


if __name__ == "__main__":
    main()
