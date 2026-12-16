"""Active execution hooks: policies that drive/gate `Flow.stream(g)`."""

from .base import Stop
from .budget import BUDGET_WARN_TEXT, FINAL_TURN_AT, Budget
from .compact import Compact
from .limits import MaxAlive, MaxChildren, MaxDepth
from .wake import AutoResume, CadenceWake, WatchWake

BUILTINS = {
    cls.__name__: cls
    for cls in (
        AutoResume,
        Budget,
        CadenceWake,
        Compact,
        MaxAlive,
        MaxChildren,
        MaxDepth,
        WatchWake,
    )
}

__all__ = [
    "BUDGET_WARN_TEXT",
    "FINAL_TURN_AT",
    "AutoResume",
    "Budget",
    "CadenceWake",
    "Compact",
    "MaxAlive",
    "MaxChildren",
    "MaxDepth",
    "Stop",
    "WatchWake",
]
