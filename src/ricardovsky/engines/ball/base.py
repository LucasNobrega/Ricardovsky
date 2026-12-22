"""The ball task's interfaces (TLD-0015, TLD-0011): a BallDetector finds candidates per frame, a CandidatePicker keeps
one per frame, a FlightTracker cuts them into flights, an EventClassifier names where two flights meet."""
from abc import ABC, abstractmethod

from ricardovsky.registry import Strategy


class BallDetector(Strategy, ABC):
    """Ball candidates on every frame. Next: WASB (the TLD-0011 spike's runner-up)."""

    @abstractmethod
    def weights(self, models):
        """The weights file in the models dir, fetched if missing."""

    @abstractmethod
    def detect(self, video, weights, cuts=(), progress=None, stride=1):
        """({frame: [(x, y, conf), ...]} biggest first, frames decoded, fps, (width, height)), in source pixels.
        cuts: frames where a new shot starts. stride: answer on every stride-th frame only."""

    @abstractmethod
    def record(self):
        """What identifies the model, for the objects file's params."""


class CandidatePicker(Strategy, ABC):
    @abstractmethod
    def pick(self, cands, fps, width, ground=None, cuts=(), camera=None):
        """One detection per frame, {frame: (x, y, conf)}, from {frame: [(x, y, conf), ...]}. ground(frames, points) ->
        (n, 2) court metres of image points on the ground, NaN where the frame has no court; or None. camera(frame) gives a metric
        pinhole Camera for the current view or None if calibration is unavailable."""


class FlightTracker(Strategy, ABC):
    @abstractmethod
    def flights(self, dets, cuts, fps, width):
        """[[(frames, fit), ...] per run of the ball]: each run's flights, consecutive ones sharing their boundary frame;
        fit(frame) -> (x, y) along the flight."""

    def bridge(self, fit, frames, index, dets, fps, width):
        """Positions inside a short gap after frames[index]. An empty result leaves it unresolved."""
        return [fit(f) for f in range(frames[index] + 1, frames[index + 1])]


class EventClassifier(Strategy, ABC):
    @abstractmethod
    def classify(self, f, xy, before, after, pose=None, ground=None, court=None):
        """(kind 'hit' or 'bounce', metres on the court or None) where flight `before` meets flight `after` at frame f."""
