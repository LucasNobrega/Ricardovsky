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
        """{key: implementation} of an engine section (config.ENGINES), each built with its Params (TLD-0032). A
        section's flat keys are shared: each implementation takes the ones that are its fields. A key that no
        registered implementation of the section has is an error, but one only an unselected implementation has is
        kept, so switching an implementation is one line. [section.<name>] holds one implementation's own values, over
        the flat ones from the file; the env's RICARDOVSKY_<SECTION>_<KEY> and the overrides (e.g. make pose --model)
        win over both. A wrong name or parameter raises ConfigError naming it."""
        import ricardovsky.engines.catalog  # noqa: F401 - registers the implementations
        from ricardovsky import registry

        sources, table = self.settings.sources, {**self.settings.engines[section], **overrides}
        roles = config.ENGINES[section]
        classes = {key: self.implementation(registry, section, key, kind, table.get(key, default))
                   for key, (kind, default) in roles.items()}
        every = {name: registry.REGISTRY[kind, name] for kind, _ in roles.values() for name in registry.names(kind)}
        flat = {k: v for k, v in table.items() if k not in roles and not isinstance(v, dict)}
        tables = {k: v for k, v in table.items() if k not in roles and isinstance(v, dict)}
        known = {f.name for cls in every.values() for f in dataclasses.fields(cls.Params)}
        for k in sorted(set(flat) - known):
            raise config.ConfigError(f"{sources.get(f'{section}.{k}', 'override')}: unknown setting {section}.{k}")
        for name, values in tables.items():  # checked whether selected or not
            if name not in every:
                raise config.ConfigError(f"{sources.get(f'{section}.{name}', 'override')}: [{section}.{name}]: not an "
                                         f"implementation of [{section}] (registered: {', '.join(sorted(every))})")
            self.params(every[name].Params, f"{section}.{name}", values, self.table_sources(section, name, values), strict=True)
        built = {}
        for key, cls in classes.items():
            own = tables.get(cls.name, {})
            values = {f"{section}.{cls.name}.{k}": v for k, v in own.items()}
            for k, v in flat.items():  # later wins: the env and overrides over the table, the table over the file
                if k not in own or k in overrides or not self.from_file(section, k):
                    values[f"{section}.{k}"] = v
            where = {**self.table_sources(section, cls.name, own),
                     **{f"{section}.{k}": sources.get(f"{section}.{k}", "override") for k in flat}}
            built[key] = cls(self.params(cls.Params, None, values, where))
            if hasattr(cls, "models"):  # an engine that loads its own weights from data/models (the learned spotter)
                built[key].models = self.data.models
        return built

    def from_file(self, section, key):
        """Whether section.key was set by the toml file (not the env, not an override)."""
        src = self.settings.sources.get(f"{section}.{key}", "")
        return bool(src) and not src.startswith("RICARDOVSKY_")

    def table_sources(self, section, name, values):
        """{section.name.key: where it was set}: a table's keys come from the file that set the table."""
        src = self.settings.sources.get(f"{section}.{name}", "override")
        return {f"{section}.{name}.{k}": src for k in values}

    def pipeline(self, name=None):
        from ricardovsky import registry
        from ricardovsky.worker import pipelines  # noqa: F401 - registers worker pipelines

        return self.implementation(registry, "worker", "pipeline", "worker.pipeline",
                                   name or self.settings.worker.pipeline)(self)

    def pose(self, **overrides):
        return self.pipeline().pose(**overrides)

    def steps(self, *, pipeline=None, **pose_overrides):
        """Build an isolated strategy set for this worker run."""
        from ricardovsky.worker import steps

        plan = self.pipeline(pipeline)
        ball, track = plan.ball()
        return {s.name: s for s in [steps.PoseStep(self, plan.pose(**pose_overrides)),
                                    steps.StrokesStep(self, self.engines("strokes")["spotter"], plan),
                                    steps.CourtStep(self, self.engines("court")["detector"]),
                                    steps.ObjectsStep(self, ball, track, plan.racket(), plan)]}

    def implementation(self, registry, section, key, kind, name):
        try:
            return registry.lookup(kind, name)
        except ValueError as e:
            raise config.ConfigError(f"{self.settings.sources.get(f'{section}.{key}', 'default')}: {section}.{key} = {e}") from None

    @staticmethod
    def params(P, prefix, values, sources, strict=False):
        """P from values for its fields, each type-checked against its default, then P's own checks. values are keyed
        f"{prefix}.{field}", or, with prefix None, by their full dotted name (the last part the field; the later wins).
        strict: a key that is not a field is an error."""
        given = values.items() if prefix is None else ((f"{prefix}.{k}", v) for k, v in values.items())
        fields, mine = {f.name: f for f in dataclasses.fields(P)}, {}
        for name, v in given:
            f = fields.get(name.rsplit(".", 1)[-1])
            if f is None:
                if strict:
                    raise config.ConfigError(f"{sources.get(name, 'override')}: unknown setting {name}")
                continue
            mine[f.name] = config.checked(f.default, v, f.default, name, sources.get(name, "override"), {})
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
