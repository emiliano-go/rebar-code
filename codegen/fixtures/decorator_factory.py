"""Decorators: a factory with arguments, a plain one, stacked use."""
import functools


def retry(times: int = 2):
    """Build a retry decorator that keeps the last exception."""

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            last = None
            for _ in range(times):
                try:
                    return fn(*args, **kwargs)
                except Exception as exc:
                    last = exc
            raise last
        return wrapper
    return decorate


@retry(times=3)
@functools.lru_cache(maxsize=None)
def slow(n: int) -> int:
    """Square a number, slowly."""
    return n * n
