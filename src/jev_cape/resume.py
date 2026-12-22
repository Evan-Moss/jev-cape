"""Continue an interrupted `jev-cape judge` run from its results file."""

import json
import os
import shutil
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, BinaryIO

from jev_cape.config import ConfigError
from jev_cape.errors import InputError
from jev_cape.judge import Thresholds
from jev_cape.pairs import parse_object_line, read_pairs

RESULT_KEY = "jev_cape"


@dataclass(frozen=True)
class Done:
    """What a results file already holds: input line numbers and model names."""

    lines: frozenset[int] = frozenset()
    models: frozenset[str] = frozenset()


@dataclass(frozen=True)
class _Entry:
    """Where one result is in the file. Records stay on disk, as files may be large."""

    line: int
    offset: int
    failed: bool


def prepare(
    path: str, source: BinaryIO, thresholds: Thresholds, include_records: bool
) -> Done:
    """Check that the results in `path` belong to this run, and make it ready to add to.

    Failed lines, and a last line cut short, are removed so that they are judged again.
    Nothing is changed if a check fails, which raises `ConfigError`.
    """
    if not os.path.isfile(path):
        raise ConfigError(f"can't resume {path}: not a regular file")
    if not source.seekable():
        raise ConfigError("--resume needs an input file, not a pipe")
    with open(path, "r+b") as results:  # Writable, or there is no point starting.
        entries, models = _scan(results, path, thresholds)
        kept = [entry for entry in entries if not entry.failed]
        _check_input(kept, results, source, path, include_records)
        clean = _length(kept, results) == os.fstat(results.fileno()).st_size
    if not clean:
        _rewrite(path, kept)
    return Done(frozenset(entry.line for entry in kept), models)


def put_in_order(path: str) -> None:
    """Sort results by input line, which retrying failed lines can upset."""
    with open(path, "rb") as results:
        entries, _ = _scan(results, path)
    ordered = sorted(entries, key=lambda entry: entry.line)
    if ordered != entries:
        _rewrite(path, ordered)


def _scan(
    results: BinaryIO, path: str, thresholds: Thresholds | None = None
) -> tuple[list[_Entry], frozenset[str]]:
    entries: list[_Entry] = []
    seen: set[int] = set()
    models: set[str] = set()
    offset = 0
    for number, text in enumerate(results, start=1):
        start, offset = offset, offset + len(text)
        try:
            data = parse_object_line(text, number)
        except InputError as error:
            if not text.endswith(b"\n"):
                break  # The run was cut off while writing this line.
            raise ConfigError(f"can't resume {path}: {error}") from None
        if data is None:
            continue
        where = f"can't resume {path}: line {number}"
        details = data.get(RESULT_KEY)
        line = details.get("line") if isinstance(details, dict) else None
        if type(line) is not int or not ("decision" in details or "error" in details):
            raise ConfigError(f"{where} isn't a result from 'jev-cape judge'")
        if line in seen:
            raise ConfigError(f"{where} repeats the result for input line {line}")
        seen.add(line)
        failed = "error" in details
        entries.append(_Entry(line, start, failed))
        if failed:
            continue
        used = details.get("accept_at"), details.get("reject_at")
        if thresholds and used != (thresholds.accept_at, thresholds.reject_at):
            raise ConfigError(
                f"{where} used different thresholds (accept at {used[0]}, reject at "
                f"{used[1]})"
            )
        if isinstance(details.get("model"), str):
            models.add(details["model"])
    return entries, frozenset(models)


def _check_input(
    kept: Sequence[_Entry],
    results: BinaryIO,
    source: BinaryIO,
    path: str,
    include_records: bool,
) -> None:
    """Check each result against its input line, as far as the output allows."""
    waiting = {entry.line: entry for entry in kept}
    source.seek(0)
    for line in read_pairs(source):
        entry = waiting.pop(line.number, None)
        if entry is None:
            continue
        # The number only matters for a byte order mark, which was checked already.
        result = parse_object_line(_read(results, entry), 1)
        if line.pair is None or _text(result) != _text(
            output_data(line.data, include_records)
        ):
            raise ConfigError(
                f"can't resume {path}: its result for input line {line.number} doesn't "
                "match that line. The input or --include-records has changed"
            )
    source.seek(0)
    if waiting:
        raise ConfigError(
            f"can't resume {path}: it has a result for input line {min(waiting)}, "
            "which the input doesn't have"
        )


def output_data(data: dict[str, Any] | None, include_records: bool) -> dict[str, Any]:
    """The part of an input object that is copied to its result."""
    dropped = {RESULT_KEY} if include_records else {RESULT_KEY, "left", "right"}
    return {key: value for key, value in (data or {}).items() if key not in dropped}


def _text(data: dict[str, Any] | None) -> str:
    # Text, because Python treats 1, 1.0 and True as equal.
    return json.dumps(output_data(data, include_records=True))


def _read(results: BinaryIO, entry: _Entry) -> bytes:
    results.seek(entry.offset)
    return results.readline()


def _lines(entries: Iterable[_Entry], results: BinaryIO) -> Iterator[bytes]:
    for entry in entries:
        yield _read(results, entry).rstrip(b"\r\n") + b"\n"


def _length(entries: Iterable[_Entry], results: BinaryIO) -> int:
    return sum(len(line) for line in _lines(entries, results))


def _rewrite(path: str, entries: Sequence[_Entry]) -> None:
    """Replace the file with these entries, in one step so that none can be lost."""
    path = os.path.realpath(path)  # Keep a symbolic link, and replace its target.
    descriptor, temporary = tempfile.mkstemp(
        prefix=os.path.basename(path) + ".", suffix=".tmp", dir=os.path.dirname(path)
    )
    try:
        with open(descriptor, "wb") as output, open(path, "rb") as results:
            output.writelines(_lines(entries, results))
            output.flush()
            os.fsync(output.fileno())
        shutil.copymode(path, temporary)
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise
