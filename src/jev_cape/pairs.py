"""Record pairs and the JSONL reader."""

import json
import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from jev_cape.errors import InputError


@dataclass(frozen=True)
class Pair:
    """Two records to compare.

    `id` is for your own use, such as a database key. It is never sent to a model.
    """

    left: Mapping[str, Any]
    right: Mapping[str, Any]
    id: Any = None

    def validate(self) -> None:
        """Raise `InputError` if either record isn't usable.

        This happens when a pair is judged, not when it is created, so that one bad
        pair can't stop the code that supplies a batch.
        """
        _check_record("left", self.left)
        _check_record("right", self.right)


@dataclass(frozen=True)
class PairLine:
    """One non-blank JSONL line. Exactly one of `pair` and `error` is set.

    `data` is the whole input object, or None if the line wasn't a JSON object.
    """

    number: int
    data: dict[str, Any] | None
    pair: Pair | None = None
    error: InputError | None = None


def read_pairs(lines: Iterable[str | bytes]) -> Iterator[PairLine]:
    """Read pairs lazily from JSONL lines, such as a file opened in binary mode.

    Invalid lines are yielded with their error, so one bad line doesn't stop the rest.
    """
    for number, line in enumerate(lines, start=1):
        data = None
        try:
            data = parse_object_line(line, number)
            if data is None:
                continue
            for side in ("left", "right"):
                if side not in data:
                    raise InputError(f"'{side}' is missing")
            pair = Pair(data["left"], data["right"])
            pair.validate()
        except InputError as error:
            yield PairLine(number, data, error=InputError(error.message, line=number))
        else:
            yield PairLine(number, data, pair=pair)


def parse_object_line(line: str | bytes, number: int) -> dict[str, Any] | None:
    """Parse one JSONL line, or return None if it is blank. Raises `InputError`."""
    try:
        text = _decode(line)
        if number == 1:
            text = text.removeprefix("\ufeff")
        return _parse_object(text) if text.strip() else None
    except InputError as error:
        raise InputError(error.message, line=number) from None


def _check_record(side: str, record: object) -> None:
    if not isinstance(record, Mapping):
        raise InputError(f"'{side}' must be an object")
    if not record:
        raise InputError(f"'{side}' is empty")
    if not all(isinstance(name, str) for name in record):
        raise InputError(f"'{side}' has an attribute name that isn't a string")
    try:
        # Encoding also catches lone surrogates, which can't be sent as UTF-8.
        json.dumps(dict(record), ensure_ascii=False, allow_nan=False).encode()
    except (TypeError, ValueError, RecursionError):
        raise InputError(
            f"'{side}' has a value that can't be written as JSON"
        ) from None


def _decode(line: str | bytes) -> str:
    if isinstance(line, str):
        return line
    try:
        return line.decode("utf-8")
    except UnicodeDecodeError:
        raise InputError("not valid UTF-8") from None


def _parse_object(text: str) -> dict[str, Any]:
    # `from None` keeps the line's contents, held by the JSON error, out of tracebacks.
    try:
        data = json.loads(
            text, parse_constant=_reject_constant, parse_float=_finite_float
        )
    except json.JSONDecodeError as error:
        raise InputError(f"invalid JSON at column {error.colno}: {error.msg}") from None
    except (ValueError, RecursionError):
        raise InputError("invalid JSON: a value is too large or too deep") from None
    if not isinstance(data, dict):
        raise InputError("not a JSON object")
    return data


def _reject_constant(name: str) -> None:
    raise InputError(f"{name} is not a valid JSON number")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise InputError("a number is too large")
    return value
