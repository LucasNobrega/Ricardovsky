"""The court task's interface (TLD-0015, TLD-0014)."""
from abc import ABC, abstractmethod

from ricardovsky.registry import Strategy


class CourtDetector(Strategy, ABC):
    """The court's 14 keypoints in each camera shot of a video. Next: a keypoint model (#22, #28)."""

    @abstractmethod
    def run(self, video, metres, lines, progress=None):
        """{fps, frames, width, height, shots: [{start, end, keypoints | None, score}]}: frames as decoded, end
        exclusive, keypoints in source pixels in the model's order (metres), None where no court was found."""

    @abstractmethod
    def sample(self, video, metres, lines, n):
        """The court on n frames spread over the video, each fitted from scratch (the camera check, #50):
        ([keypoints | None], (width, height))."""
