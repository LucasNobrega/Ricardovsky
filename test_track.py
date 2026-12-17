import numpy as np

from track import smooth


def test_smooth():
    fps, n = 30, 120
    t = np.arange(n)
    truth = np.stack([100 + 50 * np.sin(t / 8), 200 + 30 * np.cos(t / 8)], axis=1)
    rng = np.random.default_rng(0)
    kps = np.zeros((n, 17, 3))
    kps[:, :, :2] = truth[:, None] + rng.normal(0, 3, (n, 17, 2))
    kps[:, :, 2] = 0.9
    kps[40:44, 0, 2] = 0.1  # short occlusion (4 frames) -> filled
    kps[80:100, 0, 2] = 0.1  # long absence (20 frames) -> stays empty
    kps[:, 1, 2] = 0.1  # never seen -> empty

    out = smooth(kps, fps)
    assert not np.isnan(out[40:44, 0]).any()
    assert np.isnan(out[80:100, 0]).all()
    assert np.isnan(out[:, 1]).all()
    raw_err = np.abs(kps[:80, 2, :2] - truth[:80]).mean()
    sm_err = np.abs(out[:80, 2] - truth[:80]).mean()
    assert sm_err < raw_err * 0.7, (raw_err, sm_err)


if __name__ == "__main__":
    test_smooth()
    print("ok")
