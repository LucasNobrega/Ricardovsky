"""Frame-local candidates and association without trajectory corrections."""
import numpy as np

from ricardovsky.engines.ball.base import CandidatePicker, FlightTracker
from ricardovsky.engines.ball.colour import ColourTrack, blobs
from ricardovsky.engines.ball.track import BallTrack, TrackParams
from ricardovsky.engines.ball.tracknet import TrackNetV3Detector
from ricardovsky.engines.between import between
from ricardovsky.registry import register


class FrameColour(ColourTrack):
    def add(self, frame, image, cut=False):
        for xy, diameter in blobs(image):
            self.candidates.setdefault(frame, {})[tuple(xy)] = diameter


@register("ball.detector", "tracknet_frame")
class FrameDetector(TrackNetV3Detector):
    """TrackNet still uses four frames internally. Colour proposals use only the current image."""

    colour_type = FrameColour


@register("ball.picker", "confidence")
class ConfidencePicker(CandidatePicker):
    Params = TrackParams

    def pick(self, cands, fps, width, ground=None, cuts=(), camera=None):
        return {f: max(row, key=lambda p: p[2]) for f, row in cands.items() if row}


@register("ball.tracker", "measured")
class MeasuredFlights(FlightTracker):
    """Singleton runs cannot create bridges or events."""
    Params = TrackParams

    def flights(self, dets, cuts, fps, width):
        for f in sorted(dets):
            yield [([f], None)]


class MeasuredBallTrack(BallTrack):
    def play(self, track, fps):
        return []

    def between(self, track, stride, fps, width, cuts):
        """(track, frames filled): the ball on the frames the detector skipped, where it could travel that far."""
        near = self.params.max_speed * width * stride / fps
        xy = between([p or (np.nan, np.nan) for p in track], stride, cuts,
                     lambda a, b: np.linalg.norm(b - a, axis=1) <= near)
        out = [None if np.isnan(p).any() else tuple(map(float, p)) for p in xy]
        return out, [f for f, p in enumerate(out) if p and track[f] is None]
