"""Settings self-check (TLD-0008), stdlib only: python -m tests.test_config"""
import tempfile
import tomllib
from dataclasses import fields
from pathlib import Path

from ricardovsky import config
from ricardovsky.engines.pose.params import PoseParams

TMP = Path(tempfile.mkdtemp())
EXAMPLE = Path(__file__).parent.parent / "ricardovsky.example.toml"


def toml(text):
    path = TMP / "ricardovsky.toml"
    path.write_text(text)
    return path


def fails(text="", env=None, path=None):
    try:
        cfg = config.read(path or toml(text), env or {})
        config.pose_params(cfg, PoseParams)
    except config.ConfigError as e:
        return str(e)
    raise AssertionError(f"accepted: {text!r} {env}")


def test_layers():
    cfg = config.read(TMP / "missing.toml", {})  # no file: every default
    assert cfg["upload"] == config.DEFAULTS["upload"] and cfg["ui"] == config.DEFAULTS["ui"] and cfg["pose"] == {}
    assert cfg["worker"] == {"host": "local", "motion_corrections": False}  # TLD-0013: the worker runs on this PC unless told otherwise
    assert config.pose_params(cfg, PoseParams) == PoseParams()

    path = toml("[upload]\nmax_mb = 10\n[ui]\nlayers = { raw_points = true }\n[pose]\nconf = 0.3\n")
    cfg = config.read(path, {})
    assert cfg["upload"]["max_mb"] == 10 and cfg["ui"]["layers"] == {"overlay": True, "skeleton": True, "raw_points": True, "court": True, "ball": True, "racket": True}
    assert config.pose_params(cfg, PoseParams).conf == 0.3

    env = {"RICARDOVSKY_UPLOAD_MAX_MB": "20", "RICARDOVSKY_POSE_CONF": "0.4", "RICARDOVSKY_UI_PLAYBACK_RATES": "[0.1, 1]",
           "RICARDOVSKY_POSE_MODEL": "other.pt", "RICARDOVSKY_PATHS_VIDEOS": "/mnt/hdd/v", "RICARDOVSKY_HOST_PORT": "9000"}
    cfg = config.read(path, env)  # env beats the file; RICARDOVSKY_HOST_* are compose's, from make, not settings
    assert cfg["upload"]["max_mb"] == 20 and cfg["ui"]["playback_rates"] == [0.1, 1]
    assert cfg["paths"] == {"data": "data", "videos": "/mnt/hdd/v"} and cfg["server"] == {"port": 8000}  # TLD-0020
    assert config.pose_params(cfg, PoseParams) == PoseParams(conf=0.4, model="other.pt")
    assert config.read(None, {"RICARDOVSKY_CONFIG": str(path)})["upload"]["max_mb"] == 10


def test_errors():
    assert fails("[server]\nport = 0\n").endswith("server.port = 0: expected a port, 1 to 65535")
    assert fails("[paths]\ndata = ''\n").endswith("paths.data = '': expected a folder")
    assert fails("[upload]\nmax_md = 10\n") == f"{TMP}/ricardovsky.toml: unknown setting upload.max_md"
    assert fails("[uploads]\n") == f"{TMP}/ricardovsky.toml: unknown section [uploads]"
    assert fails("[ui]\nlayers = { skel = true }\n").endswith("unknown setting ui.layers.skel")
    assert fails("[upload]\nmax_mb = '10'\n").endswith("upload.max_mb = '10': expected int")
    assert fails("[upload]\nmax_mb = 0\n").endswith("upload.max_mb = 0: expected > 0")
    assert fails("[upload]\nextensions = ['mp4']\n").endswith("""expected a non-empty list like [".mp4"]""")
    assert fails("[ui]\nplayback_rates = []\n").endswith("expected a non-empty list of positive numbers")
    assert fails("[pose]\nconf = 1.5\n") == f"{TMP}/ricardovsky.toml: pose.conf = 1.5: expected 0 < conf <= 1"
    assert fails("[pose]\nwindow = 0.2\n") == f"{TMP}/ricardovsky.toml: unknown setting pose.window"
    assert fails("[pose]\npolyorder = 2.0\n").endswith("pose.polyorder = 2.0: expected int")
    assert fails(env={"RICARDOVSKY_POSE_CONF": "0"}, path=TMP / "missing.toml") == \
        "RICARDOVSKY_POSE_CONF: pose.conf = 0: expected 0 < conf <= 1"
    assert fails('[worker]\nhost = "gpu@box"\n').endswith(
        """worker.host = 'gpu@box': expected "local" (another machine comes with TLD-0013 phase 2)""")
    assert fails("[upload\n").startswith(f"{TMP}/ricardovsky.toml: ")  # not TOML


def test_example_names_every_setting():
    """ricardovsky.example.toml is the docs: it loads, and it lists every key with its default."""
    cfg = config.read(EXAMPLE, {})
    example = tomllib.loads(EXAMPLE.read_text())
    assert example["upload"] == config.DEFAULTS["upload"] and example["ui"] == config.DEFAULTS["ui"]
    assert example["worker"] == config.DEFAULTS["worker"]
    assert example["paths"] == config.DEFAULTS["paths"] and example["server"] == config.DEFAULTS["server"]
    assert config.pose_params(cfg, PoseParams) == PoseParams()
    assert set(example["pose"]) == {f.name for f in fields(PoseParams)} | set(config.ENGINES["pose"])
    for section, keys in config.ENGINES.items():  # every engine section names its default implementations
        assert {k: example[section][k] for k in keys} == {k: default for k, (_, default) in keys.items()}, section


if __name__ == "__main__":
    test_layers()
    test_errors()
    test_example_names_every_setting()
    print("ok")
