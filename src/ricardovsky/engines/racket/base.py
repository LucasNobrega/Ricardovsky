"""The racket task's interfaces (TLD-0015, TLD-0011)."""
from abc import ABC, abstractmethod

from ricardovsky.registry import Strategy


class RacketDetector(Strategy, ABC):
    @abstractmethod
    def weights(self, models):
        """The weights file in the models dir (it may not exist yet: make train-racket makes it)."""

    @abstractmethod
    def detect(self, video, weights, progress=None, total=None, *, pose=None, hand=None, selector=None,
               stride=1):
        """Per decoded frame, racket candidates (guided detectors can restrict to the near player):
         [[(box [cx, cy, w, h], kp [[x, y, conf] x 5]), ...], ...] in source pixels. stride: look at every stride-th frame only, the others are []."""


class NearRacketSelector(Strategy, ABC):
    @abstractmethod
    def near(self, rackets, joints, hand=None):
        """The near player's racket (box, kp) in one frame, or None. joints: that frame's smooth pose keypoints."""
