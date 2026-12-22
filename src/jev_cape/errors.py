"""Errors raised by jev-cape. Messages never contain record contents or API keys."""


class JevCapeError(Exception):
    """Base class for all jev-cape errors."""


class InputError(JevCapeError):
    """A pair is invalid. `line` is its JSONL line number, starting at 1, if known."""

    def __init__(self, message: str, *, line: int | None = None) -> None:
        super().__init__(message if line is None else f"line {line}: {message}")
        self.message = message
        self.line = line


class ResponseError(JevCapeError):
    """A backend's answer is missing or invalid."""


class BackendError(JevCapeError):
    """A request to a backend failed."""


class FatalBackendError(BackendError):
    """A request failed in a way that would affect every pair, such as a bad key."""


class RateLimitError(FatalBackendError):
    """Many pairs in a row were refused with HTTP 429, so the limit isn't lifting."""
