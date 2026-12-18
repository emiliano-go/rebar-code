"""Async service: async context managers, async iteration, an async generator."""
import asyncio


class Client:
    """A connection wrapped as an async context manager."""

    def __init__(self, conn):
        self.conn = conn

    async def __aenter__(self):
        await self.conn.open()
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.conn.close()

    async def fetch(self, url: str) -> bytes:
        async with self as c:
            data = await c.conn.read(url)
        return data


async def stream(rows, *, limit: int = 3):
    """Yield at most limit rows, with a pause between them."""
    sent = 0
    async for row in rows:
        if sent >= limit:
            break
        sent += 1
        await asyncio.sleep(0)
        yield row
