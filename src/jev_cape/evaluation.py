"""Compare results with known answers, and suggest a threshold for accepting.

A false merge is a non-match that was accepted. A missed match is a match that was
rejected.
"""

import math
import random
from bisect import bisect_left
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal
from enum import StrEnum
from typing import Any

from jev_cape.errors import InputError
from jev_cape.judge import Decision, Reason, Thresholds
from jev_cape.pairs import parse_object_line

CONFIDENCE = 0.95

_ANSWERS = {"positive": True, "negative": False}
_NO_ANSWER = {None, "unsure", "no_judgement"}


@dataclass(frozen=True)
class Labelled:
    """A judged pair whose answer is known. `probability` is None for a refusal."""

    is_match: bool
    probability: float | None
    line: int | None = None
    id: Any = None


@dataclass(frozen=True)
class Evaluation:
    """What a pair of thresholds does to labelled pairs."""

    thresholds: Thresholds
    matches: int
    non_matches: int
    accepted: int
    rejected: int
    deferred: int
    # Most confident first.
    false_merges: Sequence[Labelled]
    missed_matches: Sequence[Labelled]
    # At a single cut-off of 0.5. None if there are no matches to find or claim.
    f1: float | None


class Outcome(StrEnum):
    """Whether a suggested threshold kept to the limit on pairs it wasn't chosen on."""

    SHOWN = "shown"
    TOO_FEW = "too_few"
    ABOVE = "above"
    NONE_FOUND = "none_found"


@dataclass(frozen=True)
class Suggestion:
    """A suggested `accept_at`, and how it did on the half used to check it."""

    outcome: Outcome
    max_error: float
    accept_at: float | None = None
    check: Evaluation | None = None


@dataclass(frozen=True)
class Results:
    """The labelled pairs in the output of `jev-cape judge`."""

    labelled: Sequence[Labelled]
    thresholds: frozenset[Thresholds]
    models: frozenset[str]
    unlabelled: int
    failed: int


def evaluate(labelled: Iterable[Labelled], thresholds: Thresholds) -> Evaluation:
    """Count the decisions and mistakes that `thresholds` would give."""
    pairs = list(labelled)
    decided: dict[Decision, list[Labelled]] = {decision: [] for decision in Decision}
    found = claimed = 0
    for pair in pairs:
        if pair.probability is None:
            decided[Decision.DEFER].append(pair)
            continue
        decided[thresholds.decide(pair.probability)].append(pair)
        if pair.probability >= 0.5:
            claimed += 1
            found += pair.is_match
    matches = sum(pair.is_match for pair in pairs)
    accepted, rejected = decided[Decision.ACCEPT], decided[Decision.REJECT]
    return Evaluation(
        thresholds=thresholds,
        matches=matches,
        non_matches=len(pairs) - matches,
        accepted=len(accepted),
        rejected=len(rejected),
        deferred=len(decided[Decision.DEFER]),
        false_merges=sorted(
            (pair for pair in accepted if not pair.is_match),
            key=lambda pair: -(pair.probability or 0),
        ),
        missed_matches=sorted(
            (pair for pair in rejected if pair.is_match),
            key=lambda pair: pair.probability or 0,
        ),
        f1=2 * found / (matches + claimed) if matches + claimed else None,
    )


def suggest(
    labelled: Iterable[Labelled], thresholds: Thresholds, max_error: float
) -> Suggestion:
    """Find the lowest `accept_at` that keeps false merges to `max_error`.

    It is chosen on a random half of the pairs and checked on the other half. The split
    is the same each time. `reject_at` is left as it is.
    """
    if not 0 < max_error < 0.5:
        raise ValueError("the maximum error must be above 0 and below 0.5")
    pairs = list(labelled)
    random.Random(0).shuffle(pairs)
    middle = len(pairs) // 2
    accept_at = _lowest_accept_at(pairs[:middle], thresholds.reject_at, max_error)
    if accept_at is None:
        return Suggestion(Outcome.NONE_FOUND, max_error)
    check = evaluate(pairs[middle:], Thresholds(accept_at, thresholds.reject_at))
    errors = len(check.false_merges)
    limit = upper_limit(errors, check.accepted)
    if limit is None:
        outcome = Outcome.TOO_FEW
    elif limit <= max_error:
        outcome = Outcome.SHOWN
    elif errors / check.accepted <= max_error:
        outcome = Outcome.TOO_FEW
    else:
        outcome = Outcome.ABOVE
    return Suggestion(outcome, max_error, accept_at, check)


def upper_limit(errors: int, total: int) -> float | None:
    """The highest true error rate that `errors` out of `total` plausibly allows.

    This is the one-sided 95% Clopper-Pearson limit. It is None if `total` is 0.
    """
    if total == 0:
        return None
    if errors == total:
        return 1.0
    low, high = errors / total, 1.0
    for _ in range(60):
        middle = (low + high) / 2
        if _chance_of_at_most(errors, total, middle) > 1 - CONFIDENCE:
            low = middle
        else:
            high = middle
    return high


def read_results(lines: Iterable[str | bytes]) -> Results:
    """Read the output of `jev-cape judge`. Raises `InputError` on a bad line."""
    labelled = []
    thresholds = set()
    models = set()
    unlabelled = failed = 0
    for number, line in enumerate(lines, start=1):
        data = parse_object_line(line, number)
        if data is None:
            continue
        result = data.get("jev_cape")
        if not isinstance(result, dict):
            raise InputError("this isn't a result from 'jev-cape judge'", line=number)
        if "error" in result:
            failed += 1
            continue
        judgement = data.get("judgement")
        if not isinstance(judgement, str | None) or not (
            judgement in _ANSWERS or judgement in _NO_ANSWER
        ):
            raise InputError(
                "'judgement' must be positive, negative, unsure or no_judgement",
                line=number,
            )
        if judgement in _NO_ANSWER:
            unlabelled += 1
            continue
        try:
            thresholds.add(Thresholds(result["accept_at"], result["reject_at"]))
            probability = _probability(result)
        except (KeyError, TypeError, ValueError):
            raise InputError("the result is incomplete or damaged", line=number) from (
                None
            )
        if isinstance(result.get("model"), str):
            models.add(result["model"])
        labelled.append(
            Labelled(
                _ANSWERS[judgement], probability, result.get("line"), data.get("id")
            )
        )
    return Results(
        labelled, frozenset(thresholds), frozenset(models), unlabelled, failed
    )


def _probability(result: dict[str, Any]) -> float | None:
    probability = result["probability"]
    if result["reason"] == Reason.REFUSAL and probability is None:
        return None
    if isinstance(probability, bool) or not 0 <= probability <= 1:
        raise ValueError
    return probability


def _lowest_accept_at(
    pairs: Iterable[Labelled], reject_at: float, max_error: float
) -> float | None:
    scores: dict[bool, list[float]] = {True: [], False: []}
    for pair in pairs:
        if pair.probability is not None:
            scores[pair.is_match].append(pair.probability)
    for values in scores.values():
        values.sort()
    lowest = max(0.5, reject_at)
    candidates = {_round_up(score) for values in scores.values() for score in values}
    for candidate in sorted(candidates):
        if candidate < lowest:
            continue
        merges, errors = (
            len(scores[kind]) - bisect_left(scores[kind], candidate)
            for kind in (True, False)
        )
        # Rounding up can leave nothing to accept.
        if merges + errors and errors / (merges + errors) <= max_error:
            return candidate
    return None


def _round_up(probability: float) -> float:
    """Round up to four decimal places, without binary rounding surprises."""
    return float(
        Decimal(str(probability)).quantize(Decimal("0.0001"), rounding=ROUND_CEILING)
    )


def _chance_of_at_most(errors: int, total: int, rate: float) -> float:
    """The binomial chance of `errors` or fewer. `rate` must be above errors/total."""
    term = math.exp(
        math.lgamma(total + 1)
        - math.lgamma(errors + 1)
        - math.lgamma(total - errors + 1)
        + errors * math.log(rate)
        + (total - errors) * math.log1p(-rate)
    )
    # From the largest term down, so it can stop when the rest no longer matter.
    chance = term
    for count in range(errors, 0, -1):
        term *= count * (1 - rate) / ((total - count + 1) * rate)
        chance += term
        if term < chance * 1e-17:
            break
    return chance
