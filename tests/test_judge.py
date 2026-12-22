import asyncio
import math

import pytest

from jev_cape import (
    DEFAULT_QUESTION,
    Answer,
    BackendError,
    Decision,
    FatalBackendError,
    InputError,
    Judge,
    Question,
    Reason,
    ResponseError,
    Result,
    Thresholds,
    json_object,
    read_pairs,
    record_lines,
)
from jev_cape.testing import FakeBackend

LEFT = {"name": "Acme Ltd"}
RIGHT = {"name": "ACME Limited"}


def judge(replies, left=LEFT, right=RIGHT, **settings):
    return asyncio.run(Judge(FakeBackend(replies), **settings).judge(left, right))


# Thresholds


@pytest.mark.parametrize(
    ("probability", "decision"),
    [
        (0.0, "reject"),
        (math.nextafter(0.05, 0), "reject"),
        (0.05, "reject"),
        (math.nextafter(0.05, 1), "defer"),
        (0.5, "defer"),
        (math.nextafter(0.95, 0), "defer"),
        (0.95, "accept"),
        (math.nextafter(0.95, 1), "accept"),
        (1.0, "accept"),
        (0, "reject"),
        (1, "accept"),
    ],
)
def test_default_thresholds(probability, decision):
    assert Thresholds().decide(probability) == decision
    assert judge(probability).decision == decision


@pytest.mark.parametrize(
    ("probability", "decision"),
    [(math.nextafter(0.5, 0), "reject"), (0.5, "accept"), (0.51, "accept")],
)
def test_equal_thresholds_never_defer(probability, decision):
    assert Thresholds(accept_at=0.5, reject_at=0.5).decide(probability) == decision


def test_widest_thresholds_defer_everything_but_certainty():
    thresholds = Thresholds(accept_at=1, reject_at=0)
    decisions = [thresholds.decide(p) for p in (0, 1e-9, 1 - 1e-9, 1)]
    assert decisions == ["reject", "defer", "defer", "accept"]


@pytest.mark.parametrize(
    ("accept_at", "reject_at"),
    [
        (0.4, 0.6),
        (1.01, 0.05),
        (0.95, -0.01),
        (float("nan"), 0.05),
        (0.95, float("nan")),
        (float("inf"), 0.05),
    ],
)
def test_invalid_thresholds(accept_at, reject_at):
    with pytest.raises(ValueError, match="reject_at <= accept_at"):
        Thresholds(accept_at=accept_at, reject_at=reject_at)


# Judging


def test_result_carries_everything_the_backend_reported():
    answer = Answer(0.97, model="m-1", input_tokens=190, output_tokens=2, cost=4e-6)
    thresholds = Thresholds(accept_at=0.9, reject_at=0.1)
    assert judge(answer, thresholds=thresholds) == Result(
        decision=Decision.ACCEPT,
        probability=0.97,
        reason=Reason.THRESHOLD,
        thresholds=thresholds,
        model="m-1",
        input_tokens=190,
        output_tokens=2,
        cost=4e-6,
    )


def test_unreported_details_are_none():
    result = judge(0.5)
    assert result.thresholds == Thresholds(accept_at=0.95, reject_at=0.05)
    assert (result.model, result.input_tokens, result.output_tokens) == (None,) * 3
    assert result.cost is None


@pytest.mark.parametrize(
    "thresholds", [Thresholds(), Thresholds(0.5, 0.5), Thresholds(0, 0)]
)
def test_refusal_always_defers(thresholds):
    result = judge(Answer(None, refused=True, model="m-1"), thresholds=thresholds)
    assert result.decision is Decision.DEFER
    assert result.reason is Reason.REFUSAL
    assert result.probability is None
    assert result.model == "m-1"


def test_backend_gets_the_default_text_and_question():
    backend = FakeBackend(0.5)
    asyncio.run(Judge(backend).judge(LEFT, RIGHT))
    assert backend.calls == [(record_lines(LEFT, RIGHT), DEFAULT_QUESTION)]


@pytest.mark.parametrize(
    "serialiser", [json_object, lambda left, right: f"{left['name']}|{right['name']}"]
)
def test_custom_serialiser_and_question(serialiser):
    backend = FakeBackend(0.5)
    question = Question("Same company?", "Same", "Different")
    judge = Judge(backend, serialiser=serialiser, question=question)
    asyncio.run(judge.judge(LEFT, RIGHT))
    assert backend.calls == [(serialiser(LEFT, RIGHT), question)]


@pytest.mark.parametrize(
    ("left", "right"), [({}, RIGHT), (LEFT, None), (LEFT, {"a": float("nan")})]
)
def test_invalid_pairs_never_reach_the_backend(left, right):
    backend = FakeBackend(0.99)
    with pytest.raises(InputError):
        asyncio.run(Judge(backend).judge(left, right))
    assert backend.calls == []


@pytest.mark.parametrize("error", [BackendError, FatalBackendError, ResponseError])
def test_backend_errors_are_raised_not_turned_into_decisions(error):
    with pytest.raises(error, match="broken"):
        judge(error("broken"))


def test_an_invalid_probability_is_an_error():
    with pytest.raises(ResponseError):
        judge(1.5)


@pytest.mark.parametrize("fail", [False, True])
def test_async_with_closes_the_backend(fail):
    backend = FakeBackend(BackendError("broken") if fail else 0.5)

    async def run():
        async with Judge(backend) as judge:
            assert not backend.closed
            await judge.judge(LEFT, RIGHT)

    if fail:
        with pytest.raises(BackendError):
            asyncio.run(run())
    else:
        asyncio.run(run())
    assert backend.closed


def test_jsonl_to_decisions_offline():
    lines = [
        '{"left": {"n": 1}, "right": {"n": 1}, "judgement": "positive"}',
        '{"left": {"n": 1}, "right": {"n": 2}, "judgement": "negative"}',
        '{"left": {"n": 1}, "right": {"m": 1}, "judgement": "unsure"}',
    ]
    backend = FakeBackend([0.99, 0.01, 0.6])

    async def run():
        async with Judge(backend) as judge:
            return [
                (await judge.judge(line.pair.left, line.pair.right)).decision
                for line in read_pairs(lines)
            ]

    assert asyncio.run(run()) == ["accept", "reject", "defer"]
    assert not any("judgement" in state for state, _ in backend.calls)


# FakeBackend


def test_fake_backend_uses_replies_in_order_then_fails():
    backend = FakeBackend([0.1, BackendError("broken"), 0.2])

    async def run():
        assert (await backend.ask("a", DEFAULT_QUESTION)).probability == 0.1
        with pytest.raises(BackendError, match="broken"):
            await backend.ask("b", DEFAULT_QUESTION)
        assert (await backend.ask("c", DEFAULT_QUESTION)).probability == 0.2
        with pytest.raises(AssertionError, match="no replies left"):
            await backend.ask("d", DEFAULT_QUESTION)

    asyncio.run(run())
    assert [state for state, _ in backend.calls] == ["a", "b", "c", "d"]


@pytest.mark.parametrize("reply", [0, 0.0, 0.7, Answer(0.7)])
def test_fake_backend_repeats_a_single_reply(reply):
    backend = FakeBackend(reply)

    async def run():
        return [await backend.ask("x", DEFAULT_QUESTION) for _ in range(3)]

    assert len(set(asyncio.run(run()))) == 1
