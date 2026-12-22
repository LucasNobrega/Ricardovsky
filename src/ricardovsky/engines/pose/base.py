"""The pose task's interfaces (TLD-0015): a PoseEstimator tracks every person, a PlayerStitcher follows the near
player through them, a Smoother cleans the player's keypoints in time. All three take PoseParams."""
from abc import ABC, abstractmethod

from ricardovsky.engines.pose.params import PoseParams
from ricardovsky.registry import Strategy


class PoseEstimator(Strategy, ABC):
    """Pose and tracking on every frame. Next: other pose models."""

    models = None
    Params = PoseParams

    @abstractmethod
    def track(self, video, progress=None, stride=1):
        """(boxes {track id: {sample: (cx, cy, w, h)}}, keypoints {(track id, sample): (17, 3) x, y, conf}, samples),
        in source pixels; sample i is frame i * stride. progress(frames read so far) after every sample; an exception it
        raises stops it."""

    @abstractmethod
    def version(self):
        """The model library's version, for the pose file's params record."""


class PlayerStitcher(Strategy, ABC):
    """The near player's, or the far player's, track id per frame. Next: one person across changeovers (re-ID, #43)."""

    Params = PoseParams

    @abstractmethod
    def stitch(self, boxes, fps, ground=None, half="near", picks=()):
        """({frame: track id}, sorted frames where the id changes). ground(frames, points) -> (n, 2) court metres
        (NaN without a court), or None. half: "near" or "far" (TLD-0022; the far one needs ground). picks: [(frame, x,
        y)], the owner's clicks on this player (#49), which seed it instead of the stitcher's own choice."""


class Smoother(Strategy, ABC):
    """Gap fill and smoothing of one player's keypoints. Next: a Kalman smoother."""

    Params = PoseParams

    @abstractmethod
    def smooth(self, kps, fps, cuts=()):
        """(frames, 17, 3) x, y, conf -> (frames, 17, 2), NaN where unseen; never across a cut."""
