"""Shared hook return types."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Stop:
    """Returned from `before_step` to transition an `Agent` to `IDLE` without taking its step."""

    reason: str
