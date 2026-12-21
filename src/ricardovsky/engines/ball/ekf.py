"""Monocular ball association in court metres. Depth is inferred, never a ground-plane observation."""
import numpy as np

from ricardovsky.domain import court

GRAVITY = 9.81  # m/s², court z points up


def observation(camera, position):
    """Pinhole observation and its 2x6 Jacobian with respect to (x, y, z, vx, vy, vz)."""
    p = camera.p
    q = p[:, :3] @ position + p[:, 3]
    if not np.isfinite(q).all() or q[2] <= 0:
        return None
    pixel = q[:2] / q[2]
    h = np.zeros((2, 6))
    h[:, :3] = (p[:2, :3] - np.outer(pixel, p[2, :3])) / q[2]
    return pixel, h


def initial_position(camera, pixel, sigma):
    """Closest point on the viewing ray to a broad court/height prior, weighted by axis scales.
    Keep the uncertainty along the ray. The two transverse directions come from detector noise.
    """
    p = camera.p
    try:
        inverse = np.linalg.inv(p[:, :3])
    except np.linalg.LinAlgError:
        return None
    origin = -inverse @ p[:, 3]
    ray = inverse @ [*pixel, 1.]
    mean = np.array([0., 0., 1.5])
    scale = np.array([court.DOUBLES, court.HALF_LENGTH, 1.2])
    precision = ray @ (ray / scale**2)
    depth = ray @ ((mean - origin) / scale**2) / precision
    if depth <= 0 or not np.isfinite(depth):
        return None
    position = origin + depth * ray
    if position[2] < 0:  # the prior can pull a very near observation below the ground
        if origin[2] <= 0:
            return None
        depth = -origin[2] / ray[2]
        position = origin + depth * ray
    transverse = depth * sigma * inverse[:, :2]
    return position, np.outer(ray, ray) / precision + transverse @ transverse.T


class CourtMotion:
    """Six-state EKF. Predict in metres, gate and correct with noisy image detections in pixels."""

    @classmethod
    def start(cls, frame, candidate, width, params, camera):
        sigma = width * params.measurement_noise / max(.1, candidate[2])
        seed = initial_position(camera, candidate[:2], sigma)
        if seed is None:
            return None
        return cls(frame, candidate, width, params, *seed)

    def __init__(self, frame, candidate, width, params, position, covariance):
        self.frame, self.last = frame, np.array(candidate[:2])
        self.width, self.params = width, params
        self.state = np.r_[position, np.zeros(3)]
        self.cov = np.zeros((6, 6))
        self.cov[:3, :3] = covariance
        self.cov[3:, 3:] = np.eye(3) * 25**2  # unknown launch velocity, m/s

    def predict(self, dt):
        transition = np.eye(6)
        transition[:3, 3:] = dt * np.eye(3)
        impulse = np.vstack([.5 * dt**2 * np.eye(3), dt * np.eye(3)])
        predicted = transition @ self.state - GRAVITY * impulse[:, 2]
        cov = transition @ self.cov @ transition.T + self.params.acceleration_mps2**2 * (impulse @ impulse.T)
        return predicted, cov

    def associate(self, candidates, dt, pixel, projected_cov):
        best = None
        for candidate in candidates:
            z = np.array(candidate[:2])
            if np.linalg.norm(z - self.last) > self.params.max_speed * self.width * dt:
                continue
            innovation = z - pixel
            sigma = self.width * self.params.measurement_noise / max(.1, candidate[2])
            noise = np.eye(2) * sigma**2
            s = projected_cov + noise
            distance = innovation @ np.linalg.solve(s, innovation)
            cost = distance + np.linalg.slogdet(s)[1] - 2 * np.log(max(.1, candidate[2]))
            if distance <= self.params.gate**2 and (best is None or cost < best[0]):
                best = cost, candidate, z, innovation, s, noise
        return best

    def update(self, f, candidates, fps, camera):
        dt = (f - self.frame) / fps
        predicted, cov = self.predict(dt)
        projected = observation(camera, predicted[:3])
        if projected is None:
            return None
        pixel, h = projected
        best = self.associate(candidates, dt, pixel, h @ cov @ h.T)
        if best is None:
            return None
        _, candidate, z, innovation, s, noise = best
        gain = np.linalg.solve(s, h @ cov).T
        state = predicted + gain @ innovation
        # A floor crossing or a camera-plane crossing invalidates this flight. Let the alternate restart.
        if state[2] < -.25 or observation(camera, state[:3]) is None:
            return None
        residual = np.eye(6) - gain @ h
        self.cov = residual @ cov @ residual.T + gain @ noise @ gain.T  # Joseph form
        self.state, self.frame, self.last = state, f, z
        return candidate
