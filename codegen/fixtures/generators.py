"""Generators: plain, delegating, an expression, and an async one."""
from typing import Iterator


def countdown(n: int) -> Iterator[int]:
    while n > 0:
        yield n
        n -= 1


def chained(rows):
    for row in rows:
        yield from countdown(row)


def squares(rows):
    return (r * r for r in rows if r)


async def agen(rows):
    for row in rows:
        yield row
