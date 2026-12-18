"""A class inside a function, a method inside it, a function inside a method."""


def build(kind: str):
    """Build a worker class that prefixes values with kind."""
    prefix = kind + ":"

    class Worker:
        """A worker."""

        def run(self, value: str) -> str:
            def label(v):
                return prefix + v
            return label(value)

        class Config:
            retries: int = 2

    return Worker
