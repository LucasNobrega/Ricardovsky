"""Who is who (TLD-0035) on synthetic segments: a changeover, a segment colour can't decide, the colour of a
picture. python -m tests.test_people"""
import numpy as np

from ricardovsky.engines.pose.people import JOINTS, assign, look, segments


def test_segments():
    raw = np.full((10, 17, 3), np.nan)
    raw[[1, 2, 5, 6, 8]] = 1
    assert [(a, b, list(f)) for a, b, f in segments(raw, [5])] == [(1, 2, [1, 2]), (5, 8, [5, 6, 8])]


def test_changeover():
    """The players change ends at frame 100; after 200 a near segment looks half like each, and the far segment at the
    same time decides it."""
    A, B = np.r_[1.0, 0, 0, 0], np.r_[0, 0, 1.0, 0]
    seg = lambda a, b, look: (a, b, np.arange(a, b + 1), look)
    near = [seg(0, 99, A), seg(100, 199, B), seg(200, 299, 0.48 * A + 0.52 * B), seg(400, 450, None)]
    far = [seg(0, 99, B), seg(100, 199, A), seg(200, 299, A), seg(300, 350, B)]
    assert assign(near, far) == ([0, 1, 1, 0], [1, 0, 0, 1]), assign(near, far)  # no look, no link: its half's
    n, f = assign(far, near)  # the halves swapped: person 0 is the first near segment's
    assert (n, f[:3]) == ([0, 1, 1, 0], [1, 0, 0]), (n, f)  # f[3]: no look, no link, either
    assert assign([seg(0, 9, None)], [seg(0, 9, None)]) == ([0], [1])


def test_look():
    img = np.zeros((200, 200, 3), np.uint8)
    img[40:100] = (0, 0, 255)  # a red shirt (BGR)
    img[100:160] = (255, 0, 0)  # blue shorts
    k = np.zeros((17, 3))
    k[JOINTS, 2] = 0.9
    k[[5, 6, 11, 12, 13, 14], :2] = [[60, 45], [140, 45], [60, 99], [140, 99], [60, 155], [140, 155]]
    h = look(img, k, 0.5)
    shirt, shorts = np.split(h, 2)
    assert abs(shirt.sum() - 1) < 1e-6 and abs(shorts.sum() - 1) < 1e-6
    assert shirt.argmax() != shorts.argmax() and shirt.max() > 0.9 and shorts.max() > 0.9
    k[13, 2] = 0.2
    assert look(img, k, 0.5) is None, "a knee unseen: no shorts"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
