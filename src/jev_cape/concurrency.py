"""Run an async function over many items at once, keeping their order."""

import asyncio
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
)
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")

# Reading ahead keeps other items moving while one slow item holds up the output.
READ_AHEAD = 4


async def ordered_map(
    function: Callable[[T], Awaitable[R]],
    items: Iterable[T] | AsyncIterable[T],
    concurrency: int,
) -> AsyncGenerator[R, None]:
    """Yield `function(item)` for each item, in order.

    At most `concurrency` calls run at once, and at most `READ_AHEAD * concurrency`
    items are held, counting results that haven't been used yet.

    If a call raises, no further calls start. Results for earlier items are still
    yielded, and then the exception is raised. An error from `items` works the same way.
    """
    running = asyncio.Semaphore(concurrency)
    places = asyncio.Semaphore(READ_AHEAD * concurrency)
    # Holds calls in order, then None at the end or an exception from `items`.
    queue: asyncio.Queue[asyncio.Task[R] | Exception | None] = asyncio.Queue()
    tasks: set[asyncio.Task[R]] = set()
    failed = False

    async def run(item: T) -> R:
        nonlocal failed
        async with running:
            if failed:
                # The failed item comes earlier, so nothing waits for this one.
                raise asyncio.CancelledError
            try:
                return await function(item)
            except BaseException:
                failed = True
                raise

    async def feed() -> None:
        try:
            source = _iterate(items)
            while True:
                await places.acquire()
                if failed:
                    break
                try:
                    item = await anext(source)
                except StopAsyncIteration:
                    break
                task = asyncio.create_task(run(item))
                tasks.add(task)
                queue.put_nowait(task)
        except Exception as error:
            queue.put_nowait(error)
        else:
            queue.put_nowait(None)

    feeder = asyncio.create_task(feed())
    try:
        while (entry := await queue.get()) is not None:
            if isinstance(entry, Exception):
                raise entry
            result = await entry
            tasks.discard(entry)
            yield result
            places.release()
    finally:
        unfinished = [feeder, *tasks]
        for task in unfinished:
            task.cancel()
        await asyncio.gather(*unfinished, return_exceptions=True)


def _iterate(items: Iterable[T] | AsyncIterable[T]) -> AsyncIterator[T]:
    if isinstance(items, AsyncIterable):
        return aiter(items)
    return _iterate_sync(items)


async def _iterate_sync(items: Iterable[T]) -> AsyncIterator[T]:
    for item in items:
        yield item
