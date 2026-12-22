"""Settings (TLD-0008): code defaults < ricardovsky.toml < env RICARDOVSKY_<SECTION>_<KEY>. Read once per process,
so a change needs a restart. The engine sections ([pose], [court], [ball], [racket], [strokes]) are passed through as
dicts: each names its implementations (ENGINES) next to their parameters, and the worker's composition root (app.py)
checks them against the implementations' Params when it builds them (TLD-0015)."""
import copy
import dataclasses
import functools
import os
import tomllib
from dataclasses import dataclass

DEFAULTS = {
    "server": {"port": 8000},  # the host port; the app is always bound to 127.0.0.1 (make reads it for compose)
    "paths": {"data": "data", "videos": ""},  # relative to the checkout; videos "" = the data dir (TLD-0020)
    "upload": {"max_mb": 1024, "extensions": [".mp4", ".webm", ".mov"]},
    "ui": {"contact_show_s": 0.2, "playback_rates": [0.25, 0.5, 1, 2, 4],
           "layers": {"overlay": True, "skeleton": True, "raw_points": False, "court": True, "ball": True, "racket": True}, "skeleton_scale": 1.0,
           "live_lag_s": 0.2},
    "pose": {},
    "worker": {"host": "local", "pipeline": "baseline"},
    "labelling": {"racket_test": [], "min_test_rackets": 100},
    "court": {},
    "ball": {},
    "racket": {},
    "strokes": {},
}
ENGINES = {  # section -> {key naming an implementation: (registry kind, default implementation)}
    "pose": {"estimator": ("pose.estimator", "yolo"), "stitcher": ("pose.stitcher", "largest"),
             "smoother": ("pose.smoother", "savitzky_golay")},
    "court": {"detector": ("court.detector", "line_fit")},
    "ball": {"detector": ("ball.detector", "tracknet_v3"), "picker": ("ball.picker", "nearest"),
             "tracker": ("ball.tracker", "quadratic"), "events": ("ball.events", "court")},
    "racket": {"detector": ("racket.detector", "yolo"), "selector": ("racket.selector", "wrist"),
               "tracker": ("racket.tracker", "held"), "validator": ("racket.validator", "geometry")},
    "strokes": {"spotter": ("strokes.spotter", "learned")},
}
RULES = {  # setting -> (check, what was expected)
    "server.port": (lambda v: 0 < v < 65536, "a port, 1 to 65535"),
    "paths.data": (lambda v: v != "", "a folder"),
    "upload.max_mb": (lambda v: v > 0, "> 0"),
    "upload.extensions": (lambda v: v and all(isinstance(e, str) and e.startswith(".") for e in v),
                          'a non-empty list like [".mp4"]'),
    "ui.contact_show_s": (lambda v: v >= 0, ">= 0"),
    "ui.playback_rates": (lambda v: v and all(type(r) in (int, float) and r > 0 for r in v),
                          "a non-empty list of positive numbers"),
    "ui.skeleton_scale": (lambda v: v > 0, "> 0"),
    "ui.live_lag_s": (lambda v: v >= 0, ">= 0"),
    "labelling.racket_test": (lambda v: all(isinstance(f, str) and f for f in v), "a list of video filenames"),
    "labelling.min_test_rackets": (lambda v: v >= 0, ">= 0"),
    "worker.host": (lambda v: v == "local", '"local" (another machine comes with TLD-0013 phase 2)'),
}


class ConfigError(ValueError):
    pass


def literal(text):
    """An env value as a TOML literal (0.4, true, [0.25, 1]); anything else is a plain string."""
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return text


def checked(current, value, default, name, source, sources):
    """value merged over current, after checking it against the default's type (tables key by key) and RULES."""
    if isinstance(default, dict):
        if not isinstance(value, dict):
            raise ConfigError(f"{source}: {name} = {value!r}: expected a table")
        out = dict(current)
        for k, v in value.items():
            if k not in default:
                raise ConfigError(f"{source}: unknown setting {name}.{k}")
            out[k] = checked(current[k], v, default[k], f"{name}.{k}", source, sources)
        return out
    if not (type(value) is type(default) or (type(default) is float and type(value) is int)):
        raise ConfigError(f"{source}: {name} = {value!r}: expected {type(default).__name__}")
    check, want = RULES.get(name, (lambda v: True, ""))
    if not check(value):
        raise ConfigError(f"{source}: {name} = {value!r}: expected {want}")
    sources[name] = source
    return value


def read(path=None, env=None):
    """{section: {key: value}} plus "sources": {"section.key": the file or env var that set it}."""
    env = os.environ if env is None else env
    path = str(path or env.get("RICARDOVSKY_CONFIG", "ricardovsky.toml"))
    cfg, sources = copy.deepcopy(DEFAULTS), {}
    for source, data in file_layer(path) + env_layers(env):
        for section, table in data.items():
            if section not in DEFAULTS or not isinstance(table, dict):
                raise ConfigError(f"{source}: unknown section [{section}]")
            for key, value in table.items():
                merge(cfg, sources, source, section, key, value)
    cfg["sources"] = sources
    return cfg


def file_layer(path):
    """[(path, its tables)], or [] when there is no file."""
    if not os.path.isfile(path):
        return []
    try:
        with open(path, "rb") as f:
            return [(path, tomllib.load(f))]
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from None


def env_layers(env):
    """[(name, {section: {key: value}})] for each RICARDOVSKY_<SECTION>_<KEY>, in name order."""
    return [(name, {section: {name.removeprefix(prefix).lower(): literal(text)}})
            for name, text in sorted(env.items()) for section in DEFAULTS
            if name.startswith(prefix := f"RICARDOVSKY_{section.upper()}_")]


def merge(cfg, sources, source, section, key, value):
    """One setting from one layer into cfg, checked; an engine section passes through for its Params to check."""
    if section == "worker" and key == "motion_corrections":  # earlier baseline configuration
        checked(False, value, False, "worker.motion_corrections", source, sources)
        key, value = "pipeline", "motion" if value else "baseline"
    name = f"{section}.{key}"
    if section in ENGINES:
        cfg[section][key], sources[name] = value, source
    elif key not in DEFAULTS[section]:
        raise ConfigError(f"{source}: unknown setting {name}")
    else:
        cfg[section][key] = checked(cfg[section][key], value, DEFAULTS[section][key], name, source, sources)


@dataclass(frozen=True)
class Server:
    port: int


@dataclass(frozen=True)
class Paths:
    data: str
    videos: str  # "" = the data dir


@dataclass(frozen=True)
class Upload:
    max_mb: int
    extensions: list


@dataclass(frozen=True)
class Ui:
    contact_show_s: float
    playback_rates: list
    layers: dict
    skeleton_scale: float
    live_lag_s: float


@dataclass(frozen=True)
class Worker:
    host: str
    pipeline: str


@dataclass(frozen=True)
class Labelling:
    racket_test: list  # the videos whose racket labels are the test set (TLD-0027); [] = a stable hash picks ~20 %
    min_test_rackets: int  # our test set decides a promotion from this many rackets; below, RacketVision's does


@dataclass(frozen=True)
class Settings:
    """The checked settings, one typed section each. The engine sections stay dicts (see ENGINES)."""
    server: Server
    paths: Paths
    upload: Upload
    ui: Ui
    worker: Worker
    labelling: Labelling
    pose: dict
    sources: dict  # "section.key" -> the file or env var that set it
    engines: dict  # section -> its table as set, e.g. {"court": {"detector": "line_fit", "min_score": 0.8}}

    @classmethod
    def read(cls, path=None, env=None):
        cfg = read(path, env)
        return cls(Server(**cfg["server"]), Paths(**cfg["paths"]), Upload(**cfg["upload"]), Ui(**cfg["ui"]), Worker(**cfg["worker"]),
                   Labelling(**cfg["labelling"]), cfg["pose"], cfg["sources"],
                   {section: cfg[section] for section in ENGINES})

    def page(self):
        """What the pages need: an allowlist, never paths or pose internals."""
        return {"ui": dataclasses.asdict(self.ui), "upload": dataclasses.asdict(self.upload)}

    def pose_params(self, PoseParams):
        return pose_params({"pose": self.pose, "sources": self.sources}, PoseParams)


@functools.cache
def load():
    """The settings of this process, read once (a change needs a restart)."""
    return Settings.read()


def pose_params(cfg, PoseParams):
    """The engine's PoseParams from [pose] (its implementation names aside); its errors name the file or env var."""
    values = {k: v for k, v in cfg["pose"].items() if k not in ENGINES["pose"]}
    try:
        return PoseParams(**values)
    except TypeError:
        bad = sorted(set(values) - set(PoseParams.__dataclass_fields__))
        raise ConfigError(f"{cfg['sources'][f'pose.{bad[0]}']}: unknown setting pose.{bad[0]}") from None
    except ValueError as e:
        key = str(e).split(" ", 1)[0]
        raise ConfigError(f"{cfg['sources'].get(key, 'default')}: {e}") from None
