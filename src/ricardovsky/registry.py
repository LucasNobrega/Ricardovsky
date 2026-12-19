"""The registry (TLD-0015): every algorithm registers under (kind, name), e.g. ("court.detector", "line_fit"), and
the composition root (app.py) builds the one the settings name. Stdlib only."""
REGISTRY = {}  # (kind, name) -> class


class Strategy:
    """An algorithm behind an abstract base: built with its Params (a frozen dataclass, defaults when None)."""

    Params = None
    name = None

    def __init__(self, params=None):
        self.params = params if params is not None else self.Params()


def register(kind, name):
    """Class decorator: the class is the implementation `name` of `kind`."""
    def add(cls):
        REGISTRY[kind, name] = cls
        cls.name = name
        return cls
    return add


def names(kind):
    return sorted(n for k, n in REGISTRY if k == kind)


def lookup(kind, name):
    """The class registered as name for kind; ValueError naming the registered ones otherwise."""
    if (kind, name) not in REGISTRY:
        raise ValueError(f"{name!r}: expected one of {', '.join(repr(n) for n in names(kind))}")
    return REGISTRY[kind, name]
