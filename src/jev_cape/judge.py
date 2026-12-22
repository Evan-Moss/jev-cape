"""Judge pairs: serialise, ask a backend, and compare the answer with thresholds."""

from collections.abc import AsyncGenerator, AsyncIterable, Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import TracebackType
from typing import Any, Self

from jev_cape.backends import DEFAULT_QUESTION, Backend, Question
from jev_cape.concurrency import ordered_map
from jev_cape.errors import FatalBackendError, JevCapeError
from jev_cape.pairs import Pair
from jev_cape.serialisers import Serialiser, record_lines
from jev_cape.system_one import SystemOneBackend


class Decision(StrEnum):
    ACCEPT = "accept"
    REJECT = "reject"
    DEFER = "defer"


class Reason(StrEnum):
    """Why a decision was made."""

    THRESHOLD = "threshold"
    REFUSAL = "refusal"


@dataclass(frozen=True)
class Thresholds:
    """Accept at or above `accept_at`, reject at or below `reject_at`, else defer.

    The defaults are the paper's cascade rule. Equal thresholds turn deferral off, and
    a probability exactly on both is accepted.
    """

    accept_at: float = 0.95
    reject_at: float = 0.05

    def __post_init__(self) -> None:
        # Written so that NaN fails too.
        if not 0 <= self.reject_at <= self.accept_at <= 1:
            raise ValueError("thresholds must satisfy 0 <= reject_at <= accept_at <= 1")

    def decide(self, probability: float) -> Decision:
        if probability >= self.accept_at:
            return Decision.ACCEPT
        if probability <= self.reject_at:
            return Decision.REJECT
        return Decision.DEFER


@dataclass(frozen=True)
class Result:
    """The decision for one pair. `probability` is None if the model refused."""

    decision: Decision
    probability: float | None
    reason: Reason
    thresholds: Thresholds
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost: float | None = None


@dataclass(frozen=True)
class Judged:
    """One pair from a batch. Exactly one of `result` and `error` is set."""

    pair: Pair
    result: Result | None = None
    error: JevCapeError | None = None


class Judge:
    """Judges whether pairs of records are the same entity.

    Without a backend, it uses OpenRouter with the default model. Use it with
    `async with`, which closes the backend at the end.
    """

    def __init__(
        self,
        backend: Backend | None = None,
        *,
        serialiser: Serialiser = record_lines,
        question: Question = DEFAULT_QUESTION,
        thresholds: Thresholds | None = None,
    ) -> None:
        self.backend = SystemOneBackend.openrouter() if backend is None else backend
        self.serialiser = serialiser
        self.question = question
        self.thresholds = Thresholds() if thresholds is None else thresholds

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.backend.aclose()

    async def judge(self, left: Mapping[str, Any], right: Mapping[str, Any]) -> Result:
        """Judge one pair. Raises `JevCapeError` if the pair or its answer is bad."""
        return await self._judge(Pair(left, right))

    def judge_many(
        self, pairs: Iterable[Pair] | AsyncIterable[Pair], *, concurrency: int = 8
    ) -> AsyncGenerator[Judged, None]:
        """Judge many pairs, up to `concurrency` at once, and yield them in order.

        Pairs are read a few at a time, so they can come from a large file or query. A
        plain iterable is read on the event loop, so a slow one holds up requests.

        A pair that fails is yielded with its error. A `FatalBackendError`, such as a
        bad key, is raised instead, after the results for earlier pairs.
        """
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        return ordered_map(self._judge_one, pairs, concurrency)

    async def _judge_one(self, pair: Pair) -> Judged:
        if not isinstance(pair, Pair):
            raise TypeError(f"expected a Pair, not {type(pair).__name__}")
        try:
            return Judged(pair, result=await self._judge(pair))
        except FatalBackendError:
            raise
        except JevCapeError as error:
            return Judged(pair, error=error)

    async def _judge(self, pair: Pair) -> Result:
        pair.validate()
        state = self.serialiser(pair.left, pair.right)
        answer = await self.backend.ask(state, self.question)
        if answer.probability is None:
            decision, reason = Decision.DEFER, Reason.REFUSAL
        else:
            decision = self.thresholds.decide(answer.probability)
            reason = Reason.THRESHOLD
        return Result(
            decision=decision,
            probability=answer.probability,
            reason=reason,
            thresholds=self.thresholds,
            model=answer.model,
            input_tokens=answer.input_tokens,
            output_tokens=answer.output_tokens,
            cost=answer.cost,
        )
