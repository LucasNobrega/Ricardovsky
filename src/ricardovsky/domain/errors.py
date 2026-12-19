"""What can go wrong in a request, without HTTP: the API maps each to its status code in one handler."""


class NotFound(LookupError):  # 404
    pass


class Conflict(Exception):  # 409
    pass


class Invalid(ValueError):  # 422
    pass


class TooLarge(Exception):  # 413
    pass


class NoSpace(OSError):  # 507
    pass
