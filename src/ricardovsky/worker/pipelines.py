"""Registered worker pipelines compose the algorithms for a run. No per-frame mode switches."""
from abc import ABC, abstractmethod
from typing import ClassVar

from ricardovsky.engines.ball.baseline import MeasuredBallTrack
from ricardovsky.engines.ball.track import BallTrack
from ricardovsky.engines.between import stride
from ricardovsky.engines.pose.baseline import MeasuredPosePipeline
from ricardovsky.engines.pose.params import PoseParams
from ricardovsky.engines.pose.pipeline import PosePipeline
from ricardovsky.registry import register


class WorkerPipeline(ABC):
    ball_options: ClassVar[dict] = {}
    racket_options: ClassVar[dict] = {}
    ball_track = BallTrack

    def __init__(self, app):
        self.app = app

    @abstractmethod
    def pose(self, **overrides):
        """Build the pose pipeline used by the worker and CLI."""

    def ball(self):
        engines = self.app.engines("ball", **self.ball_options)
        track = self.ball_track(engines.pop("tracker"), engines.pop("events"))
        return engines, track

    def stride(self, fps):
        """The ball and the racket are looked for on one frame in this many."""
        return 1

    def racket(self):
        return self.app.engines("racket", **self.racket_options)

    @staticmethod
    @abstractmethod
    def coordinates(doc):
        """Select the pose coordinates consumed by object and stroke steps."""


@register("worker.pipeline", "motion")
class MotionPipeline(WorkerPipeline):
    """Original engines, including configured stitching, flight fitting and grip attachment."""

    def pose(self, **overrides):
        return PosePipeline(**self.app.engines("pose", **overrides))

    @staticmethod
    def coordinates(doc):
        return doc["smooth"]


@register("worker.pipeline", "baseline")
class DetectionPipeline(WorkerPipeline):
    """Per-frame measurements. Model weights and confidence settings still come from the engine sections."""

    ball_options: ClassVar[dict] = {"detector": "tracknet_frame", "picker": "confidence", "tracker": "measured"}
    racket_options: ClassVar[dict] = {"tracker": "measured"}
    ball_track = MeasuredBallTrack

    def stride(self, fps):
        return stride(fps, self.app.settings.pose_params(PoseParams).max_fps)

    def pose(self, **overrides):
        settings = {**overrides, "smoother": "measured"}
        # Picks require persistent IDs. Keep the same unsmoothed measurements in both cases.
        picked = MeasuredPosePipeline(**self.app.engines("pose", **settings))
        automatic = overrides.get("automatic", self.app.settings.pose_params(PoseParams).automatic)
        settings.update(estimator="yolo_frame", stitcher=automatic)
        return MeasuredPosePipeline(**self.app.engines("pose", **settings), picked=picked)

    @staticmethod
    def coordinates(doc):
        if "raw" not in doc or doc.get("params", {}).get("pipeline") == "baseline":  # smooth: raw, and the frames between
            return doc["smooth"]
        return [[p[:2] if p else None for p in row] for row in doc["raw"]]
