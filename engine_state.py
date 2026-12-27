"""Shared state values without importing audio or models."""
from enum import Enum, auto


class EngineState(Enum):
    IDLE = auto()
    LOADING = auto()
    READY = auto()
    STARTING = auto()
    RUNNING = auto()
    ERROR = auto()
