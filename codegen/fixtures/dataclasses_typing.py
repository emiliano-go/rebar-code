"""Dataclass fields and typing generics."""
from dataclasses import dataclass, field
from typing import Generic, Optional, TypeVar

T = TypeVar("T")


@dataclass
class Box(Generic[T]):
    """A typed box."""

    value: Optional[T] = None
    items: list[str] = field(default_factory=list)

    def map(self, fn) -> "Box":
        return Box(fn(self.value))


@dataclass(frozen=True)
class Point:
    x: float
    y: float = 0.0

    def norm(self) -> float:
        return (self.x ** 2 + self.y ** 2) ** 0.5
