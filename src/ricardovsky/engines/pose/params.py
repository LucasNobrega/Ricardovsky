"""The pose run's settings (stdlib only: the worker checks them at startup without loading torch)."""
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class PoseParams:
    """The pose run's knobs (TLD-0008): defaults here, values from [pose] in ricardovsky.toml, all recorded in params."""
    hands: bool = True
    hand_net: str = "cuda"  # the hand networks: "cuda", in batches, or "mediapipe": its own package, on the CPU
    model: str = "yolo26m-pose.pt"
    tracker: str = "botsort.yaml"
    conf: float = 0.5  # min keypoint confidence to trust
    max_gap_s: float = 0.25  # longest gap to fill
    window_s: float = 0.15  # Savitzky-Golay window
    polyorder: int = 2
    max_wait_s: float = 0.5  # stitch: longest wait between two tracks of the player
    min_height: float = 0.5  # stitch: a re-seed after a cut is at least this share of the first seed's height
    min_seed_s: float = 1.0  # stitch: shortest track that can seed
    max_overlap_s: float = 0.5  # ordinary overlap limit, doubled for sustained crossfades
    max_fps: float = 30.0  # pose on every k-th frame, k = round(fps / max_fps), the smoother fills between; 0: every frame
    automatic: str = "follow"  # baseline pipeline, no picks: "follow" one near player per shot, or "frame": the largest in each frame (TLD-0042)
    players: str = "both"  # "both": the far player too, as a second track (needs the court, TLD-0022); "near": only the near one

    def __post_init__(self):
        for f in fields(self):
            v = getattr(self, f.name)
            if not (type(v) is f.type or (f.type is float and type(v) is int)):
                raise ValueError(f"pose.{f.name} = {v!r}: expected {f.type.__name__}")
        rules = {"conf": (0 < self.conf <= 1, "0 < conf <= 1"), "max_gap_s": (self.max_gap_s >= 0, ">= 0"),
                 "window_s": (self.window_s > 0, "> 0"), "polyorder": (0 <= self.polyorder < 5, "0 <= polyorder < 5"),
                 "max_wait_s": (self.max_wait_s >= 0, ">= 0"), "min_height": (self.min_height > 0, "> 0"),
                 "min_seed_s": (self.min_seed_s >= 0, ">= 0"), "max_overlap_s": (self.max_overlap_s >= 0, ">= 0"),
                 "max_fps": (self.max_fps >= 0, ">= 0 (0: every frame)"),
                 "automatic": (self.automatic in ("follow", "frame"), '"follow" or "frame"'),
                 "hand_net": (self.hand_net in ("cuda", "mediapipe"), '"cuda" or "mediapipe"'),
                 "players": (self.players in ("both", "near"), '"both" or "near"')}
        for k, (ok, want) in rules.items():
            if not ok:
                raise ValueError(f"pose.{k} = {getattr(self, k)!r}: expected {want}")
