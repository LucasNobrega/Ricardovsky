"""Close-up yellow-green balls, in the detector's 512 x 288 BGR input."""
import math

import cv2
import numpy as np


def blobs(image):
    mask = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (25, 75, 85), (48, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        _, _, w, h = cv2.boundingRect(contour)
        if not 8 <= min(w, h) <= max(w, h) <= 34 or min(w, h) < .66 * max(w, h):
            continue
        (x, y), radius = cv2.minEnclosingCircle(contour)
        if cv2.contourArea(contour) >= .56 * math.pi * radius**2:
            yield np.array([x, y]), 2 * radius


def distance(track, frame, point, size):
    last, xy, diameter = track[-1]
    if not .67 < size / diameter < 1.5:
        return math.inf
    if len(track) == 1:
        return np.linalg.norm(point - xy) / (2 * diameter)
    prev, old, _ = track[-2]
    predicted = xy + (xy - old) * (frame - last) / (last - prev)
    return np.linalg.norm(point - predicted) / diameter


def slow_turn(track, size):
    """A foreshortened approach can travel very little before reversing at impact."""
    if len(track) < 12:
        return False
    for _, pivot, _ in track[-5:-2]:
        incoming = pivot - track[0][1]
        outgoing = track[-1][1] - pivot
        if (np.linalg.norm(incoming) > 1.2 * size and np.linalg.norm(outgoing) > .7 * size
                and np.dot(incoming, outgoing) < 0):
            return True
    return False


class ColourTrack:
    """Require motion over several frames before offering candidates to the flight tracker."""

    def __init__(self):
        self.active = []
        self.candidates = {}

    def add(self, frame, image, cut=False):
        if cut:
            self.active.clear()
        self.active = [t for t in self.active if frame - t[-1][0] <= 2]
        for point, size in blobs(image):
            matches = [(distance(t, frame, point, size), i) for i, t in enumerate(self.active) if t[-1][0] < frame]
            cost, index = min(matches, default=(math.inf, None))
            if cost > 1:
                self.active.append([(frame, point, size)])
                continue
            track = self.active[index]
            if np.linalg.norm(track[-1][1] - point) < .25:
                track[-1] = (frame, point, size)
                continue
            track.append((frame, point, size))
            del track[:-36]
            recent = track[-12:]
            if len(recent) >= 4 and np.linalg.norm(recent[0][1] - point) > 3 * size:
                confirmed = recent
            elif slow_turn(track, size):
                confirmed = track
            else:
                continue
            for f, xy, diameter in confirmed:
                self.candidates.setdefault(f, {})[tuple(xy)] = diameter

    def merge(self, neural, scale):
        out = {f: list(candidates) for f, candidates in neural.items()}
        for f, candidates in self.candidates.items():
            row = out.setdefault(f, [])
            for (x, y), diameter in candidates.items():
                if any(math.hypot(x-u/scale[0], y-v/scale[1]) < diameter/2 for u, v, _ in row):
                    continue
                row.append((round(float(x)*scale[0], 1), round(float(y)*scale[1], 1), .55))
        return out
