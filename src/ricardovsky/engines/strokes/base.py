"""The strokes task's interface (TLD-0015, TLD-0010)."""
from abc import ABC, abstractmethod

from ricardovsky.registry import Strategy

TYPES = ["serve", "forehand", "backhand", "forehand_slice", "backhand_slice", "unknown"]  # what a spotter can call


class StrokeSpotter(Strategy, ABC):
    """The near player's strokes from the pose file. Next: a learned classifier (phase 6)."""

    @abstractmethod
    def detect(self, pose, hand="right", objects=None):
        """[{type, start_s, contact_s, end_s, score}] from a pose file (contract v1), the player's hand and the objects
        file (the ball and the near racket, TLD-0011), or None when there is none."""
