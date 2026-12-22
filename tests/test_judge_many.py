import asyncio
import gc
from contextlib import aclosing

import pytest

from jev_cape import (
    Answer,
    BackendError,
    FatalBackendError,
    InputError,
    Judge,
    Pair,
    ResponseError,
    read_pairs,
)
from jev_cape.concurrency import READ_AHEAD
from jev_cape.testing import FakeBackend


def make_pairs(count):
    return [Pair({"n": n}, {"n": n}, id=n) for n in range(count)]


def number(state):
    """The pair's number, from its default serialisation."""
    return int(state.rsplit(" ", 1)[1])


class ControlledBackend:
    """Holds each request until it is released, and records what is running."""

    def __init__(self):
        self.started = []
        self.cancelled = []
        self.running = 0
        self.most_running = 0
        self.gates = {}

    def gate(self, n):
        return self.gates.setdefault(n, asyncio.get_running_loop().create_future())

    def release(self, n, reply=0.99):
        if isinstance(reply, Exception):
            self.gate(n).set_exception(reply)
        else:
            self.gate(n).set_result(Answer(reply))

    async def ask(self, state, question):
        n = number(state)
        self.started.append(n)
        self.running += 1
        self.most_running = max(self.most_running, self.running)
        try:
            return await self.gate(n)
        except asyncio.CancelledError:
            self.cancelled.append(n)
            raise
        finally:
            self.running -= 1

    async def aclose(self):
        pass


async def settle():
    """Let every task run until it has to wait."""
    for _ in range(200):
        await asyncio.sleep(0)


def run(coroutine):
    """Run a test, and fail it if it hangs, leaks a task or loses an exception."""
    problems = []

    async def checked():
        loop = asyncio.get_running_loop()
        loop.set_exception_handler(lambda loop, context: problems.append(context))
        async with asyncio.timeout(5):
            result = await coroutine
        assert asyncio.all_tasks() == {asyncio.current_task()}
        gc.collect()
        return result

    result = asyncio.run(checked())
    assert problems == []
    return result


async def collect(batch):
    """Everything a batch yields, and the exception that ended it, if any."""
    items = []
    try:
        async for item in batch:
            items.append(item)
    except Exception as error:
        return items, error
    return items, None


def judge_all(replies, pairs, **settings):
    backend = FakeBackend(replies)
    items, error = run(collect(Judge(backend).judge_many(pairs, **settings)))
    return items, error, backend


# Results


@pytest.mark.parametrize("concurrency", [1, 2, 8, 100])
def test_results_match_their_pairs(concurrency):
    pairs = make_pairs(50)
    replies = [n / 100 for n in range(50)]
    items, error, _ = judge_all(replies, pairs, concurrency=concurrency)
    assert error is None
    assert [item.pair for item in items] == pairs
    assert [item.pair.id for item in items] == list(range(50))
    assert [item.result.probability for item in items] == replies
    assert all(item.error is None for item in items)


def test_no_pairs():
    assert judge_all([], [])[:2] == ([], None)


def test_ids_are_never_sent():
    _, _, backend = judge_all(0.5, [Pair({"a": 1}, {"a": 2}, id="PRIVATE-ID")])
    assert "PRIVATE-ID" not in backend.calls[0][0]


def test_async_source():
    async def source():
        for pair in make_pairs(20):
            await asyncio.sleep(0)
            yield pair

    items, error, _ = judge_all(0.99, source())
    assert error is None
    assert [item.pair.id for item in items] == list(range(20))


def test_jsonl_source():
    lines = ['{"left": {"n": 1}, "right": {"n": 1}}'] * 3
    items, _, _ = judge_all(0.99, (line.pair for line in read_pairs(lines)))
    assert [item.result.decision for item in items] == ["accept"] * 3


def test_two_batches_at_once():
    async def both():
        judge = Judge(FakeBackend(0.99))
        batches = [collect(judge.judge_many(make_pairs(30))) for _ in range(2)]
        return await asyncio.gather(*batches)

    for items, error in run(both()):
        assert error is None
        assert [item.pair.id for item in items] == list(range(30))


# Order, concurrency and read-ahead


def test_order_is_kept_when_later_pairs_finish_first():
    async def test():
        backend = ControlledBackend()
        batch = asyncio.create_task(
            collect(Judge(backend).judge_many(make_pairs(4), concurrency=4))
        )
        for n in (3, 1, 2, 0):
            await settle()
            backend.release(n, n / 10)
        return await batch

    items, _ = run(test())
    assert [item.pair.id for item in items] == [0, 1, 2, 3]
    assert [item.result.probability for item in items] == [0, 0.1, 0.2, 0.3]


def test_concurrency_limit_is_reached_but_not_passed():
    async def test():
        backend = ControlledBackend()
        batch = asyncio.create_task(
            collect(Judge(backend).judge_many(make_pairs(20), concurrency=3))
        )
        await settle()
        assert backend.started == [0, 1, 2]
        for n in range(20):
            backend.release(n)
            await settle()
        await batch
        return backend

    backend = run(test())
    assert backend.most_running == 3
    assert backend.started == list(range(20))


def test_a_slow_pair_does_not_hold_up_others_until_read_ahead_is_full():
    async def test():
        backend = ControlledBackend()
        read = []

        def source():
            for pair in make_pairs(1000):
                read.append(pair.id)
                yield pair

        batch = Judge(backend).judge_many(source(), concurrency=2)
        async with aclosing(batch):
            first = asyncio.ensure_future(anext(batch))
            for n in range(1, 100):
                backend.release(n)
            await settle()
            assert not first.done()
            assert len(read) == READ_AHEAD * 2
            assert len(backend.started) == READ_AHEAD * 2
            backend.release(0)
            assert (await first).pair.id == 0

    run(test())


def test_reading_stops_while_results_are_not_used():
    async def test():
        read = []

        def source():
            for pair in make_pairs(1000):
                read.append(pair.id)
                yield pair

        async with aclosing(
            Judge(FakeBackend(0.99)).judge_many(source(), concurrency=2)
        ) as batch:
            await anext(batch)
            await settle()
            assert len(read) == READ_AHEAD * 2
            await anext(batch)
            await settle()
            assert len(read) == READ_AHEAD * 2 + 1

    run(test())


def test_results_arrive_while_a_slow_source_is_still_waiting():
    async def test():
        more = asyncio.Event()

        async def source():
            yield make_pairs(1)[0]
            await more.wait()

        async with aclosing(Judge(FakeBackend(0.99)).judge_many(source())) as batch:
            assert (await anext(batch)).pair.id == 0

    run(test())


# Failures


@pytest.mark.parametrize("error_type", [BackendError, ResponseError])
def test_one_failure_among_successes(error_type):
    replies = [0.99, error_type("broken"), 0.01]
    items, error, _ = judge_all(replies, make_pairs(3))
    assert error is None
    assert [item.result and item.result.decision for item in items] == [
        "accept",
        None,
        "reject",
    ]
    assert isinstance(items[1].error, error_type)
    assert items[1].pair.id == 1


def test_an_invalid_pair_fails_alone_and_is_not_sent():
    pairs = [make_pairs(1)[0], Pair({}, None, id="bad"), Pair({"n": 2}, {"n": 2})]
    items, error, backend = judge_all(0.99, pairs)
    assert error is None
    assert [type(item.error) for item in items] == [type(None), InputError, type(None)]
    assert items[1].pair.id == "bad"
    assert len(backend.calls) == 2


def test_refusals_are_results_not_errors():
    items, _, _ = judge_all(Answer(None, refused=True), make_pairs(2))
    assert [item.result.decision for item in items] == ["defer", "defer"]


def test_fatal_error_stops_the_batch_after_earlier_results():
    fatal = FatalBackendError("no credit")
    items, error, backend = judge_all(
        [0.99, 0.99, fatal, *[0.99] * 97], make_pairs(100), concurrency=1
    )
    assert error is fatal
    assert [item.pair.id for item in items] == [0, 1]
    assert len(backend.calls) == 3


def test_fatal_error_waits_for_earlier_pairs_but_starts_no_more():
    async def test():
        backend = ControlledBackend()
        batch = asyncio.create_task(
            collect(Judge(backend).judge_many(make_pairs(100), concurrency=3))
        )
        await settle()
        backend.release(1, FatalBackendError("bad key"))
        await settle()
        assert backend.started == [0, 1, 2]
        assert not batch.done()
        backend.release(0)
        items, error = await batch
        assert [item.pair.id for item in items] == [0]
        assert isinstance(error, FatalBackendError)
        assert backend.started == [0, 1, 2]
        assert backend.cancelled == [2]

    run(test())


def test_an_error_in_the_source_is_raised_after_earlier_results():
    def source():
        yield from make_pairs(3)
        raise OSError("database went away")

    items, error, _ = judge_all(0.99, source())
    assert [item.pair.id for item in items] == [0, 1, 2]
    assert isinstance(error, OSError)


def test_a_bug_in_a_serialiser_is_raised():
    def broken(left, right):
        raise KeyError("oops")

    batch = Judge(FakeBackend(0.99), serialiser=broken).judge_many(make_pairs(50))
    items, error = run(collect(batch))
    assert items == []
    assert isinstance(error, KeyError)


@pytest.mark.parametrize("pairs", [[({"a": 1}, {"a": 2})], [None], None, 5])
def test_wrong_input_types_are_raised(pairs):
    items, error, backend = judge_all(0.99, pairs)
    assert (items, backend.calls) == ([], [])
    assert isinstance(error, TypeError)


@pytest.mark.parametrize("concurrency", [0, -1])
def test_invalid_concurrency_is_raised_at_once(concurrency):
    with pytest.raises(ValueError, match="concurrency"):
        Judge(FakeBackend(0.5)).judge_many([], concurrency=concurrency)


# Stopping early


def test_closing_the_batch_cancels_running_requests():
    async def test():
        backend = ControlledBackend()
        async with aclosing(
            Judge(backend).judge_many(make_pairs(50), concurrency=3)
        ) as batch:
            backend.release(0)
            await anext(batch)
            await settle()
            assert backend.running == 3
        assert backend.running == 0
        assert sorted(backend.cancelled) == [1, 2, 3]

    run(test())


def test_cancelling_the_caller_cancels_running_requests():
    async def test():
        backend = ControlledBackend()
        batch = asyncio.create_task(
            collect(Judge(backend).judge_many(make_pairs(50), concurrency=3))
        )
        await settle()
        batch.cancel()
        with pytest.raises(asyncio.CancelledError):
            await batch
        assert sorted(backend.cancelled) == [0, 1, 2]
        assert backend.started == [0, 1, 2]

    run(test())


def test_many_pairs():
    items, error, backend = judge_all(0.99, make_pairs(10_000), concurrency=50)
    assert error is None
    assert [item.pair.id for item in items] == list(range(10_000))
    assert len(backend.calls) == 10_000
