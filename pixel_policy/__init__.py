"""Generic demonstration and observation interfaces for isolated synthesis."""
from .observation import Observation

__all__ = ["Observation", "Episode", "iter_episodes"]


def __getattr__(name):
    if name in ("Episode", "iter_episodes"):
        from . import demonstrations
        return getattr(demonstrations, name)
    raise AttributeError(name)
