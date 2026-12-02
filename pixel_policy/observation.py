"""Generic real-platform observation packet."""
from dataclasses import dataclass
from typing import Mapping, Optional
import numpy as np


@dataclass
class Observation:
    rgb: Optional[np.ndarray]
    initial_state: Optional[np.ndarray] = None
    robot_state: Optional[np.ndarray] = None
    rgb_views: Optional[Mapping[str, np.ndarray]] = None
    robot_state_mode: str = "current"
    timestamp: Optional[float] = None
    action_index: Optional[int] = None

    def __getitem__(self, name):
        if name not in self.__dataclass_fields__:
            raise KeyError(name)
        return getattr(self, name)

    def get(self, name, default=None):
        return getattr(self, name, default)
