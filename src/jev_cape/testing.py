"""A fake backend, for testing code that uses jev-cape without a network."""

from collections.abc import Iterable

from jev_cape.backends import Answer, Question

Reply = float | Answer | Exception


class FakeBackend:
    """Gives scripted replies and records what it was asked.

    A single reply is repeated for every call. Several replies are used once each, in
    order. A number is a probability, and an exception is raised.
    """

    def __init__(self, replies: Reply | Iterable[Reply]) -> None:
        self.calls: list[tuple[str, Question]] = []
        self.closed = False
        if isinstance(replies, int | float | Answer | Exception):
            self._repeat: Reply | None = replies
            self._script = iter(())
        else:
            self._repeat = None
            self._script = iter(replies)

    async def ask(self, state: str, question: Question) -> Answer:
        self.calls.append((state, question))
        reply = self._repeat
        if reply is None:
            reply = next(self._script, None)
        if reply is None:
            raise AssertionError("FakeBackend has no replies left")
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, Answer) else Answer(reply)

    async def aclose(self) -> None:
        self.closed = True
