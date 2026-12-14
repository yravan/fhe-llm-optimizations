"""Shared stage label for trace.py: ops are recorded under '<function>#<TAG[0]>' while it is set."""
TAG = [None]


def staged(name, fn, after=None):
    """Wrap fn so its ops are tagged `name`; afterwards the tag becomes `after` (default: restore)."""
    def wrapper(*a, **k):
        prior = TAG[0]
        TAG[0] = name
        try:
            return fn(*a, **k)
        finally:
            TAG[0] = after if after is not None else prior
    return wrapper
