"""Frame-local candidates and association without trajectory corrections."""
from ricardovsky.engines.ball.base import CandidatePicker, FlightTracker
from ricardovsky.engines.ball.colour import ColourTrack, blobs
from ricardovsky.engines.ball.track import BallTrack, TrackParams
from ricardovsky.engines.ball.tracknet import TrackNetV3Detector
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
