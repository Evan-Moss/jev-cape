"""The `jev-cape` command."""

import argparse
import asyncio
import json
import os
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from contextlib import aclosing
from dataclasses import fields
from typing import Any, BinaryIO

from jev_cape import __version__
from jev_cape.config import (
    DEFAULT_CONCURRENCY,
    SERIALISERS,
    ConfigError,
    File,
    Flags,
    build,
    load_file,
)
from jev_cape.errors import FatalBackendError, JevCapeError
from jev_cape.judge import Decision, Judge, Judged, Result, Thresholds
from jev_cape.pairs import Pair, PairLine, read_pairs
from jev_cape.system_one import DEFAULT_API_KEY_ENV, DEFAULT_MODEL, DEFAULT_URL

OK = 0
SOME_FAILED = 1
BAD_USAGE = 2
STOPPED = 3
INTERRUPTED = 130

RESULT_KEY = "jev_cape"


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    flags = Flags(**{f.name: getattr(args, f.name) for f in fields(Flags)})
    summary = Summary()
    try:
        file = load_file(args.config) if args.config else File()
        # Settings are checked before the output file is opened, which empties it.
        judge, concurrency = build(flags, file)
        with (
            _open_input(args.input) as source,
            _open_output(args.output, source) as output,
        ):
            asyncio.run(
                _run(judge, source, output, concurrency, args.include_records, summary)
            )
    except ConfigError as error:
        _say(f"error: {error}")
        return BAD_USAGE
    except KeyboardInterrupt:
        _say("interrupted")
        status = INTERRUPTED
    except BrokenPipeError:
        # The reader has gone, for example `| head`. Nothing more can be written.
        return STOPPED
    except (FatalBackendError, OSError) as error:
        _say(f"stopped: {error}")
        status = STOPPED
    else:
        status = SOME_FAILED if summary.errors else OK
    _say(str(summary))
    return status


class Summary:
    """Counts what was written."""

    def __init__(self) -> None:
        self.decisions: Counter[str] = Counter()
        self.errors = 0
        self.cost: float | None = None

    def add(self, result: Result | None) -> None:
        if result is None:
            self.errors += 1
            return
        self.decisions[result.decision] += 1
        if result.cost is not None:
            self.cost = (self.cost or 0) + result.cost

    def __str__(self) -> str:
        parts = [f"{self.decisions[decision]} {decision}" for decision in Decision]
        parts.append(f"{self.errors} failed")
        if self.cost is not None:
            parts.append(f"reported cost {self.cost:.6f}")
        return ", ".join(parts)


async def _run(
    judge: Judge,
    source: Iterable[bytes],
    output: BinaryIO,
    concurrency: int,
    include_records: bool,
    summary: Summary,
) -> None:
    async with judge:
        batch = judge.judge_many(_pairs(source), concurrency=concurrency)
        async with aclosing(batch):
            async for judged in batch:
                output.write(_output_line(judged, include_records))
                # Results cost money, so don't leave them in memory.
                output.flush()
                summary.add(judged.result)


def _pairs(source: Iterable[bytes]) -> Iterator[Pair]:
    for line in read_pairs(source):
        # A line without a valid pair becomes an invalid one, which fails unsent. That
        # keeps its place in the output.
        pair = line.pair
        yield Pair(pair and pair.left, pair and pair.right, id=line)


def _output_line(judged: Judged, include_records: bool) -> bytes:
    line: PairLine = judged.pair.id
    details: dict[str, Any] = {"line": line.number}
    if judged.result is not None:
        result = judged.result
        details |= {
            "decision": result.decision,
            "probability": result.probability,
            "reason": result.reason,
            "accept_at": result.thresholds.accept_at,
            "reject_at": result.thresholds.reject_at,
            "model": result.model,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "cost": result.cost,
        }
    else:
        error: JevCapeError | None = line.error or judged.error
        message = line.error.message if line.error else str(error)
        details["error"] = {"type": type(error).__name__, "message": message}
    data = dict(line.data or {})
    if not include_records:
        data.pop("left", None)
        data.pop("right", None)
    data[RESULT_KEY] = details
    try:
        return json.dumps(data, ensure_ascii=False).encode() + b"\n"
    except UnicodeEncodeError:
        # Broken Unicode in a key that isn't sent. Escaped, it is still valid JSON.
        return json.dumps(data).encode() + b"\n"


def _open_input(path: str) -> BinaryIO:
    if path == "-":
        return _keep_open(sys.stdin.fileno(), "rb")
    try:
        return open(path, "rb")
    except OSError as error:
        raise ConfigError(f"can't read {path}: {error.strerror}") from None


def _open_output(path: str, source: BinaryIO) -> BinaryIO:
    if path == "-":
        return _keep_open(sys.stdout.fileno(), "wb")
    try:
        if os.path.exists(path) and os.path.samestat(
            os.stat(path), os.fstat(source.fileno())
        ):
            raise ConfigError("the output file can't also be the input file")
        return open(path, "wb")
    except OSError as error:
        raise ConfigError(f"can't write {path}: {error.strerror}") from None


def _keep_open(descriptor: int, mode: str) -> BinaryIO:
    """Open a standard stream so that closing it here doesn't close the stream."""
    return open(descriptor, mode, closefd=False)


def _say(message: str) -> None:
    print(f"jev-cape: {message}", file=sys.stderr)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jev-cape",
        description="Judge whether pairs of records are the same entity.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(required=True, metavar="command")
    judge = commands.add_parser(
        "judge",
        help="judge the pairs in a JSONL file",
        description=(
            "Judge each pair in a JSONL file and write the results as JSONL. Each line "
            'must look like {"id": 1, "left": {...}, "right": {...}}. The id is '
            "optional. It and any other keys are copied to the output, but not sent."
        ),
        epilog=(
            "Exit status: 0 if every pair was judged, 1 if some failed, 2 for bad "
            "settings, 3 if the run was stopped by an error."
        ),
    )
    defaults = Thresholds()
    add = judge.add_argument
    add("input", help="JSONL file of pairs, or - for standard input")
    add("--output", default="-", metavar="FILE", help="write here (default: stdout)")
    add(
        "--include-records",
        action="store_true",
        help="repeat the left and right records in the output",
    )
    add("--config", metavar="FILE", help="TOML settings; use only files you trust")
    add("--backend", metavar="NAME", help="a backend named in the config file")
    add("--url", help=f"System One endpoint (default: {DEFAULT_URL})")
    add("--model", help=f"model name (default: {DEFAULT_MODEL})")
    add(
        "--api-key-env",
        metavar="NAME",
        help=(
            "environment variable holding the API key "
            f"(default: {DEFAULT_API_KEY_ENV}, or none with another --url)"
        ),
    )
    add("--requests-per-minute", type=float, metavar="N", help="default: no limit")
    add("--serialiser", choices=SERIALISERS, help="default: record_lines")
    add(
        "--accept-at",
        type=float,
        metavar="P",
        help=f"accept at this probability or above (default: {defaults.accept_at})",
    )
    add(
        "--reject-at",
        type=float,
        metavar="P",
        help=f"reject at this probability or below (default: {defaults.reject_at})",
    )
    add(
        "--concurrency",
        type=int,
        metavar="N",
        help=f"requests to run at once (default: {DEFAULT_CONCURRENCY})",
    )
    return parser
