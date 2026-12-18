"""Closures: capture, nonlocal, a loop variable, an accumulator."""


def counter(start: int = 0):
    value = start

    def bump(step: int = 1):
        nonlocal value
        value += step
        return value
    return bump


def make_handlers():
    handlers = []
    for i in range(3):
        def handler():
            return i
        handlers.append(handler)
    return handlers


def accumulate(rows):
    total = 0

    def add(row):
        nonlocal total
        total += row
        return total
    for row in rows:
        add(row)
    return total
