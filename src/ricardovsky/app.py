"""The composition root (TLD-0015): the one place that reads the environment and the settings and builds the shared
objects. The API, the worker and the CLI take what they need from App.get(); nothing else constructs them."""
import dataclasses
import functools

from ricardovsky import config
from ricardovsky.storage.data_dir import DataDir
from ricardovsky.storage.database import Database


class App:
    def __init__(self, data):
        self.data = data
        self.db = Database(data.db)

    @functools.cached_property
    def api(self):
        """The API's services (built on first use: the worker never needs them)."""
        from ricardovsky.api.services import Services

        return Services(self)

    @property
    def settings(self):
        return config.load()  # cached per process; tests clear the cache to change it

    def engines(self, section, **overrides):
        """{key: implementation} of an engine section (config.ENGINES), each built with its Params from the section's
        other keys (overrides win, e.g. make pose --model). A wrong name or parameter raises ConfigError naming it."""
        import ricardovsky.engines.catalog  # noqa: F401 - registers the implementations
        from ricardovsky import registry

        settings, table = self.settings, {**self.settings.engines[section], **overrides}
        classes = {key: self.implementation(registry, section, key, kind, table.get(key, default))
                   for key, (kind, default) in config.ENGINES[section].items()}
        values = {k: v for k, v in table.items() if k not in classes}
        known = {f.name for cls in classes.values() for f in dataclasses.fields(cls.Params)}
        for k in sorted(set(values) - known):
            raise config.ConfigError(f"{settings.sources.get(f'{section}.{k}', 'override')}: unknown setting {section}.{k}")
        params = {P: self.params(P, section, values, settings.sources) for P in {cls.Params for cls in classes.values()}}
        return {key: cls(params[cls.Params]) for key, cls in classes.items()}

    def pose(self, **overrides):
        """The pose pipeline [pose] names (overrides: e.g. the CLI's --model)."""
        from ricardovsky.engines.pose.pipeline import PosePipeline

        return PosePipeline(**self.engines("pose", **overrides))

    def steps(self, **pose_overrides):
        """The worker's steps {name: Step}, each with the algorithms its section names."""
        from ricardovsky.engines.ball.track import BallTrack
        from ricardovsky.worker import steps

        ball = self.engines("ball")
        track = BallTrack(ball.pop("tracker"), ball.pop("events"))
        return {s.name: s for s in [steps.PoseStep(self, self.pose(**pose_overrides)),
                                    steps.StrokesStep(self, self.engines("strokes")["spotter"]),
                                    steps.CourtStep(self, self.engines("court")["detector"]),
                                    steps.ObjectsStep(self, ball, track, self.engines("racket"))]}

    def implementation(self, registry, section, key, kind, name):
        try:
            return registry.lookup(kind, name)
        except ValueError as e:
            raise config.ConfigError(f"{self.settings.sources.get(f'{section}.{key}', 'default')}: {section}.{key} = {e}") from None

    @staticmethod
    def params(P, section, values, sources):
        """P from the section's values for its fields, each type-checked against its default, then P's own checks."""
        mine = {}
        for f in dataclasses.fields(P):
            if f.name in values:
                name = f"{section}.{f.name}"
                mine[f.name] = config.checked(f.default, values[f.name], f.default, name, sources.get(name, "override"), {})
        try:
            return P(**mine)
        except ValueError as e:
            key = str(e).split(" ", 1)[0]
            raise config.ConfigError(f"{sources.get(key, 'override')}: {e}") from None

    @classmethod
    @functools.cache
    def get(cls):
        paths = config.load().paths  # [paths] in ricardovsky.toml (TLD-0020)
        return cls(DataDir(paths.data, paths.videos or None))
