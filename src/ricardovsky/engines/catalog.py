"""Every implementation, imported so that it registers (registry.py). Cheap: torch, ultralytics and scipy load only when
a model runs, so the app (without them) can build an engine too: the camera check, #50."""
from ricardovsky.engines.ball import baseline as ball_baseline
from ricardovsky.engines.ball import kalman, track, tracknet
from ricardovsky.engines.court import line_fit
from ricardovsky.engines.pose import baseline as pose_baseline
from ricardovsky.engines.pose import smooth, stitch, yolo
from ricardovsky.engines.racket import baseline as racket_baseline
from ricardovsky.engines.racket import geometry, guided
from ricardovsky.engines.racket import track as racket_track
from ricardovsky.engines.racket import yolo as racket_yolo
from ricardovsky.engines.strokes import fusion, learned, rules

__all__ = ["ball_baseline", "fusion", "geometry", "guided", "kalman", "learned", "line_fit", "pose_baseline", "racket_baseline", "racket_track", "racket_yolo", "rules", "smooth", "stitch", "track", "tracknet", "yolo"]
