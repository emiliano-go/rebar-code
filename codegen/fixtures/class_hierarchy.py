"""A small class hierarchy: an ABC, a mixin, multiple inheritance, nesting."""
from abc import ABC, abstractmethod


class Base(ABC):
    """Base of the hierarchy."""

    registry: dict = {}

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def render(self) -> str:
        """Subclasses must render themselves."""

    @classmethod
    def make(cls, name: str) -> "Base":
        return cls(name)

    @staticmethod
    def clean(value: str) -> str:
        return value.strip()

    @property
    def label(self) -> str:
        return self.name.upper()


class Mixin:
    """Adds a prefix to whatever it is mixed into."""

    def render(self) -> str:
        return "mixin:" + super().render()


class Leaf(Base, Mixin):
    """Multiple inheritance, a nested class, a default argument."""

    def __init__(self, name: str, tag: str = "leaf"):
        super().__init__(name)
        self.tag = tag

    def render(self) -> str:
        return "%s:%s" % (self.tag, self.name)

    class Inner:
        """A nested class."""

        def deep(self):
            return Leaf.clean(" x ")
