"""Per-frame pose of a nominal racket in camera coordinates, in metres."""
import cv2
import numpy as np

# Head centre at the origin. The five annotations describe its mid-plane.
LANDMARKS = np.array([[0, -.17, 0], [0, .17, 0], [0, .515, 0], [-.13, 0, 0], [.13, 0, 0]])
ANGLES = np.linspace(0, 2*np.pi, 80, endpoint=False)
RIM = np.column_stack([.13*np.cos(ANGLES), .17*np.sin(ANGLES), np.zeros_like(ANGLES)])
PARTS = {
    "front": RIM + [0, 0, .011],
    "back": RIM - [0, 0, .011],
    "throat": [[-.078, .136, 0], [0, .31, 0], [.078, .136, 0]],
    "grip": [[-.015, .31, 0], [.015, .31, 0], [.017, .515, 0], [-.017, .515, 0]],
}


def candidates(points, camera):
    """IPPE gives both planar solutions. Refine and score in source pixels."""
    _, rotations, translations, _ = cv2.solvePnPGeneric(LANDMARKS, points, camera, None, flags=cv2.SOLVEPNP_IPPE)
    for r, t in zip(rotations, translations):
        r, t = cv2.solvePnPRefineLM(LANDMARKS, points, camera, None, r, t)
        if not np.isfinite([r, t]).all():
            continue
        rotation = cv2.Rodrigues(r)[0]
        # Reject solutions with any part crossing the camera plane.
        if t[2, 0] <= .18 or (LANDMARKS @ rotation[2] + t[2, 0]).min() <= .02:
            continue
        projected = cv2.projectPoints(LANDMARKS, r, t, camera, None)[0].reshape(-1, 2)
        error = float(np.sqrt(np.mean(np.sum((projected - points)**2, axis=1))))
        yield error, rotation, t.ravel()


def fit(points, width, height, focal):
    """Return a rendering preview, or None when the landmarks cannot support a stable fit."""
    points = np.ascontiguousarray(points, dtype=float)
    if points.shape != (5, 2) or not np.isfinite(points).all() or focal <= 0:
        return None
    span, thickness = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    if span < 4 or thickness < .5:
        return None
    camera = np.array([[focal, 0., width/2], [0., focal, height/2], [0., 0., 1.]])
    try:
        poses = sorted(candidates(points, camera), key=lambda p: p[0])
    except cv2.error:
        return None
    if not poses or poses[0][0] > max(2., .06 * span):
        return None
    error, rotation, translation = poses[0]
    ambiguous = any(other_error - error < 1 and rotation[:, 2] @ other[:, 2] < .99
                    for other_error, other, _ in poses[1:])

    def project(part):
        pixels = (np.asarray(part) @ rotation.T + translation) @ camera.T
        return (pixels[:, :2] / pixels[:, 2:]).round(2).tolist()

    return {"error": error, "ambiguous": ambiguous, "rotation": rotation.tolist(), "translation": translation.tolist(),
            **{name: project(part) for name, part in PARTS.items()}}
