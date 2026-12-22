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
from jev_cape.errors import (
    FatalBackendError,
    InputError,
    JevCapeError,
    RateLimitError,
)
from jev_cape.evaluation import Results, evaluate, read_results, suggest
from jev_cape.judge import Decision, Judge, Judged, Result, Thresholds
from jev_cape.pairs import Pair, PairLine, read_pairs
from jev_cape.report import as_json, as_text
from jev_cape.resume import RESULT_KEY, Done, output_data, prepare, put_in_order
from jev_cape.system_one import DEFAULT_API_KEY_ENV, DEFAULT_MODEL, DEFAULT_URL

OK = 0
SOME_FAILED = 1
BAD_USAGE = 2
STOPPED = 3
INTERRUPTED = 130


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return args.run(args)


def _judge(args: argparse.Namespace) -> int:
    flags = Flags(**{f.name: getattr(args, f.name) for f in fields(Flags)})
    summary = Summary()
    done = None
    advice = None
    try:
        if args.resume and args.output == "-":
            raise ConfigError("--resume needs --output, the file to add to")
        file = load_file(args.config) if args.config else File()
        # Settings are checked before the output file is opened, which empties it.
        judge, concurrency = build(flags, file)
        with _open_input(args.input) as source:
            _check_not_input(args.output, source)
            if args.resume and os.path.exists(args.output):
                done = _prepare(args, source, judge.thresholds)
                _say(f"resuming: {len(done.lines)} pairs already judged")
            with _open_output(args.output, append=done is not None) as output:
                run = _run(
                    judge,
                    source,
                    output,
                    concurrency,
                    args.include_records,
                    summary,
                    done or Done(),
                )
                try:
                    asyncio.run(run)
                finally:
                    if done is not None:
                        put_in_order(args.output)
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
        if isinstance(error, RateLimitError):
            advice = _how_to_continue(args)
    else:
        status = SOME_FAILED if summary.errors else OK
    _say(str(summary))
    if advice:
        _say(advice)
    return status


def _how_to_continue(args: argparse.Namespace) -> str:
    if args.output == "-":
        return (
            "results so far were written. To be able to continue a stopped run, use "
            "--output FILE --resume instead of standard output"
        )
    again = "" if args.resume else " with --resume added"
    return (
        f"results so far are in {args.output}. Once the limit resets, run the same "
        f"command again{again} to judge the rest"
    )


def _prepare(
    args: argparse.Namespace, source: BinaryIO, thresholds: Thresholds
) -> Done:
    try:
        return prepare(args.output, source, thresholds, args.include_records)
    except OSError as error:
        raise ConfigError(f"can't resume {args.output}: {error.strerror}") from None


def _evaluate(args: argparse.Namespace) -> int:
    try:
        with _open_input(args.input) as source:
            results = read_results(source)
        if not results.labelled:
            raise ConfigError(
                "no pairs with an answer: 'judgement' must be positive or negative"
            )
        if len(results.models) > 1:
            names = ", ".join(sorted(results.models))
            raise ConfigError(f"results from more than one model: {names}")
        thresholds = _evaluation_thresholds(args, results)
        suggestion = None
        if args.max_error is not None:
            if all(pair.is_match for pair in results.labelled):
                raise ConfigError("--max-error needs some known non-matches")
            suggestion = suggest(results.labelled, thresholds, args.max_error)
    except (InputError, ConfigError, ValueError) as error:
        _say(f"error: {error}")
        return BAD_USAGE
    except OSError as error:
        _say(f"error: can't read {args.input}: {error.strerror}")
        return BAD_USAGE
    evaluation = evaluate(results.labelled, thresholds)
    write = as_json if args.json else as_text
    try:
        with _keep_open(sys.stdout.fileno(), "wb") as output:
            text = write(results, evaluation, suggestion)
            # An ID can hold broken Unicode, which plain UTF-8 can't.
            output.write(text.encode("utf-8", "backslashreplace"))
    except BrokenPipeError:
        pass  # The reader has seen enough, for example `| head`.
    return OK


def _evaluation_thresholds(args: argparse.Namespace, results: Results) -> Thresholds:
    accept_at, reject_at = args.accept_at, args.reject_at
    if accept_at is None or reject_at is None:
        if len(results.thresholds) > 1:
            raise ConfigError(
                "the results used different thresholds, so give both --accept-at and "
                "--reject-at"
            )
        (used,) = results.thresholds
        accept_at = used.accept_at if accept_at is None else accept_at
        reject_at = used.reject_at if reject_at is None else reject_at
    return Thresholds(accept_at, reject_at)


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
    done: Done,
) -> None:
    earlier = done.models
    async with judge:
        batch = judge.judge_many(_pairs(source, done.lines), concurrency=concurrency)
        async with aclosing(batch):
            async for judged in batch:
                output.write(_output_line(judged, include_records))
                # Results cost money, so don't leave them in memory.
                output.flush()
                summary.add(judged.result)
                model = judged.result and judged.result.model
                if earlier and model and model not in earlier:
                    _say(
                        f"warning: {model} is answering, but earlier results are from "
                        f"{', '.join(sorted(earlier))}. 'evaluate' won't accept a mix"
                    )
                    earlier = frozenset()  # Say it once.


def _pairs(source: Iterable[bytes], done: frozenset[int]) -> Iterator[Pair]:
    for line in read_pairs(source):
        if line.number in done:
            continue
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
    data = output_data(line.data, include_records)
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


def _check_not_input(path: str, source: BinaryIO) -> None:
    if path == "-" or not os.path.exists(path):
        return
    if os.path.samestat(os.stat(path), os.fstat(source.fileno())):
        raise ConfigError("the output file can't also be the input file")


def _open_output(path: str, *, append: bool) -> BinaryIO:
    if path == "-":
        return _keep_open(sys.stdout.fileno(), "wb")
    try:
        return open(path, "ab" if append else "wb")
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
    _add_judge(commands)
    _add_evaluate(commands)
    return parser


def _add_judge(commands: "argparse._SubParsersAction[Any]") -> None:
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
    judge.set_defaults(run=_judge)
    defaults = Thresholds()
    add = judge.add_argument
    add("input", help="JSONL file of pairs, or - for standard input")
    add("--output", default="-", metavar="FILE", help="write here (default: stdout)")
    add(
        "--resume",
        action="store_true",
        help=(
            "keep the results already in the --output file, and judge only the pairs "
            "that are missing or failed"
        ),
    )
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


def _add_evaluate(commands: "argparse._SubParsersAction[Any]") -> None:
    evaluate = commands.add_parser(
        "evaluate",
        help="compare results with known answers",
        description=(
            "Compare the output of 'jev-cape judge' with known answers, held in each "
            "line's 'judgement' key as positive or negative. This makes no requests."
        ),
    )
    evaluate.set_defaults(run=_evaluate)
    add = evaluate.add_argument
    add("input", help="output of 'jev-cape judge', or - for standard input")
    for flag in ("--accept-at", "--reject-at"):
        add(
            flag,
            type=float,
            metavar="P",
            help="try this threshold (default: the one in the results)",
        )
    add(
        "--max-error",
        type=float,
        metavar="RATE",
        help=(
            "suggest an accept threshold that keeps false merges to this share of "
            "accepted pairs, such as 0.01"
        ),
    )
    add("--json", action="store_true", help="write JSON, with every mistake listed")
