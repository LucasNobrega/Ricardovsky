"""The motion model (TLD-0029) on a synthetic player whose segments turn with known timing: python -m tests.test_motion"""
import numpy as np

from ricardovsky.domain.motion import HEAD_M, Motion, stroke_motion

L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 5, 6, 7, 8, 9, 10, 11, 12
TAU = 0.08  # s: each turn is a logistic step of this width, its angular velocity peaking at the step's time
PEAKS = {"pelvis": 0.6, "trunk": 0.7, "elbow": 0.8, "racket": 0.9}
CONTACT = 0.95


def sig(t, t0, tau=TAU):
    return 1 / (1 + np.exp(-(t - t0) / tau))


def player(fps, seconds=1.5, spin=None):
    """(pose smooth, racket) per frame, image coordinates. A right-hander seen from behind: the hips and shoulders turn
    square (their width grows from cos 60 and cos 90 to 1), the elbow straightens from 90 to 180 degrees, the racket
    turns back 40 degrees, then 200 forward. spin: instead, everything still and the racket spinning at spin rad/s."""
    t = np.arange(round(seconds * fps)) / fps
    turn = {k: np.radians(a) * (1 - sig(t, PEAKS[k])) for k, a in (("pelvis", 60), ("trunk", 90))}
    elbow = np.radians(90 + 90 * sig(t, PEAKS["elbow"]))
    theta = np.radians(-40 * sig(t, 0.4, 0.05) + 200 * sig(t, PEAKS["racket"]))
    if spin is not None:
        turn = {k: np.zeros_like(t) for k in turn}
        elbow, theta = np.full_like(t, np.pi), spin * t
    smooth, racket = [], []
    for f in range(len(t)):
        w = {"pelvis": 60 * np.cos(turn["pelvis"][f]), "trunk": 80 * np.cos(turn["trunk"][f])}
        pt = {L_HIP: (-w["pelvis"], 0), R_HIP: (w["pelvis"], 0), L_SH: (-w["trunk"], 150), R_SH: (w["trunk"], 150)}
        sh = np.array(pt[R_SH])
        el = sh + 70 * np.array([0, -1])  # the upper arm hangs straight down
        a = -np.pi / 2 + np.pi + elbow[f]  # the forearm, elbow[f] from the upper arm (pointing back up at the shoulder)
        wr = el + 60 * np.array([np.cos(a), np.sin(a)])
        pt |= {R_EL: el, R_WR: wr, L_EL: (-80, 80), L_WR: (-80, 20)}
        d = np.array([np.cos(theta[f]), np.sin(theta[f])])
        top, bottom = wr + 166 * d, wr + 100 * d  # head 66 px: HEAD_M / 66 metres per pixel
        smooth.append([None] * 17)
        for k, (x, y) in pt.items():
            smooth[-1][k] = [600 + float(x), 500 - float(y)]
        racket.append({"kp": [[600 + top[0], 500 - top[1], 1.0], [600 + bottom[0], 500 - bottom[1], 1.0],
                              [0, 0, 0.0], [0, 0, 0.0], [0, 0, 0.0]]})
    return smooth, racket


def mirrored(smooth, racket):
    """The same player left-handed: the picture flipped left to right, so their left arm holds the racket."""
    swap = {L_SH: R_SH, R_SH: L_SH, L_EL: R_EL, R_EL: L_EL, L_WR: R_WR, R_WR: L_WR, L_HIP: R_HIP, R_HIP: L_HIP}
    flip = [[None] * 17 if j is None else [None if j[swap.get(k, k)] is None else [1200 - j[swap.get(k, k)][0], j[swap.get(k, k)][1]]
                                          for k in range(17)] for j in smooth]
    return flip, [{"kp": [[1200 - x, y, c] for x, y, c in r["kp"]]} for r in racket]


STROKE = {"id": 1, "type": "forehand", "start_s": 0.2, "end_s": 1.3, "contact_s": CONTACT}


def test_chain():
    fps = 50
    smooth, racket = player(fps)
    m = Motion(smooth, racket, "right", fps)
    # angular velocity at its peak: the logistic step's A / (4 tau)
    f = round(PEAKS["racket"] * fps)
    want = 200 / (4 * TAU)
    assert abs(m.velocity["racket"][f] - want) / want < 0.05, (m.velocity["racket"][f], want)
    f = round(PEAKS["elbow"] * fps)
    assert abs(m.velocity["elbow"][f] - 90 / (4 * TAU)) / (90 / (4 * TAU)) < 0.05, m.velocity["elbow"][f]
    assert abs(m.angles["elbow"][round(0.2 * fps)] - 90) < 1 and abs(m.angles["elbow"][-1] - 180) < 1
    r = m.stroke(STROKE)
    for k, t in PEAKS.items():  # each peak within a frame, relative to contact
        assert abs(r["sequence"][k] - (t - CONTACT)) <= 1 / fps, (k, r["sequence"][k])
    assert r["proximal_to_distal"] is True
    p = r["phases"]
    assert p["backswing"] < p["forward"] < p["contact"] == CONTACT < p["finish"] <= STROKE["end_s"], p
    assert r["drop"] is not None and r["lag_contact_deg"] is not None and len(r["series"]["t"]) == len(r["series"]["racket"])
    # a left-hander's mirror gives the same measures
    assert stroke_motion({"smooth": mirrored(smooth, racket)[0], "fps": fps}, {"racket": mirrored(smooth, racket)[1]},
                         "left", [STROKE]) == [r]
    # no contact label: contact is the head's peak speed, and the chain still reads
    r2 = m.stroke({**STROKE, "contact_s": None})
    assert r2["contact_s"] is not None and r2["sequence"]["racket"] is not None


def test_head_speed():
    fps, spin = 50, 10.0  # rad/s about a still wrist; the head's centre is 133 px out
    smooth, racket = player(fps, spin=spin)
    r = Motion(smooth, racket, "right", fps).stroke(STROKE)
    want = spin * 133 * HEAD_M / 66
    assert abs(r["head_speed"] - want) / want < 0.05, (r["head_speed"], want)


def test_frame_rate():
    """60 fps and 25 fps of the same swing: head speed within 15 %, peak times within 20 ms."""
    a, b = (Motion(*player(fps), "right", fps).stroke(STROKE) for fps in (60, 25))
    assert abs(a["head_speed"] - b["head_speed"]) / a["head_speed"] < 0.15, (a["head_speed"], b["head_speed"])
    for k in PEAKS:
        assert abs(a["sequence"][k] - b["sequence"][k]) <= 0.02, (k, a["sequence"][k], b["sequence"][k])


def test_unseen():
    """No racket: the body's chain still reads, the racket's measures are None; an empty pose gives Nones."""
    fps = 50
    smooth, _ = player(fps)
    r = Motion(smooth, None, None, fps).stroke(STROKE)
    assert r["sequence"]["pelvis"] is not None and r["sequence"]["racket"] is None and r["head_speed"] is None
    assert r["proximal_to_distal"] is True and r["phases"] is None  # pelvis, trunk, elbow in order
    r = Motion([None] * 80, None, "right", fps).stroke(STROKE)
    assert r["sequence"] == dict.fromkeys(PEAKS) and r["head_speed_peak"] is None and r["proximal_to_distal"] is None
    r = Motion(smooth, None, None, fps).stroke({**STROKE, "contact_s": None})  # no racket, no label: the wrist's peak
    assert r["contact_s"] is not None and r["sequence"]["elbow"] is not None


if __name__ == "__main__":
    test_chain()
    test_head_speed()
    test_frame_rate()
    test_unseen()
    print("test_motion: ok")
