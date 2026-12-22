"""Retain physical measurements, including the handle and original bounding box."""
from ricardovsky.engines.racket.track import NoRacketTracker
from ricardovsky.registry import register


@register("racket.tracker", "measured")
class MeasuredRacketTracker(NoRacketTracker):
    @staticmethod
    def hand_of(near, smooth):
        # With no declared dominant hand, either wrist may match in each frame.
        return None

    def track(self, near, smooth, hand, fps, cuts=()):
        return self.estimate(near, smooth, hand, fps, cuts)
