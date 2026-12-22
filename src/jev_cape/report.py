"""Write an evaluation as text for people, or as JSON for programs."""

import json
import math
from collections.abc import Sequence
from typing import Any

from jev_cape.evaluation import (
    Evaluation,
    Labelled,
    Outcome,
    Results,
    Suggestion,
    upper_limit,
)

MISTAKES_SHOWN = 20

_NOTES = """\
Before relying on these figures:
- The false merge rate depends on the mix of pairs. If everyday data has fewer true
  matches than this sample, it will be higher.
- Pairs picked for being easy or hard give rates that are too low or too high."""


def as_text(
    results: Results, evaluation: Evaluation, suggestion: Suggestion | None
) -> str:
    e = evaluation
    heading = (
        f"{len(results.labelled)} labelled pairs ({e.matches} matches, "
        f"{e.non_matches} non-matches)"
    )
    if model := _model(results):
        heading += f", model {model}"
    parts = [heading + "\n" + _thresholds(e)]
    skipped = [
        f"{count} {reason}"
        for count, reason in (
            (results.unlabelled, "without an answer"),
            (results.failed, "that failed"),
        )
        if count
    ]
    if skipped:
        parts[0] += f"\nSkipped: {', '.join(skipped)}"
    parts.append(_counts(e))
    f1 = "not available" if e.f1 is None else f"{100 * e.f1:.1f}"
    parts.append(f"F1 with a single cut-off at 0.5: {f1}")
    if not e.non_matches:
        parts.append(
            "There are no known non-matches here, so false merges can't be measured."
        )
    for title, mistakes in (
        ("False merges", e.false_merges),
        ("Missed matches", e.missed_matches),
    ):
        if mistakes:
            parts.append(_mistakes(title, mistakes))
    if suggestion:
        parts.append(_suggestion(suggestion))
    parts.append(_NOTES)
    return "\n\n".join(parts) + "\n"


def as_json(
    results: Results, evaluation: Evaluation, suggestion: Suggestion | None
) -> str:
    data: dict[str, Any] = {
        "model": _model(results),
        "unlabelled": results.unlabelled,
        "failed": results.failed,
        **_figures(evaluation),
        "suggestion": None,
    }
    if suggestion:
        data["suggestion"] = {
            "outcome": suggestion.outcome,
            "max_error": suggestion.max_error,
            "accept_at": suggestion.accept_at,
            "check": suggestion.check and _figures(suggestion.check),
        }
    return json.dumps(data, indent=2) + "\n"


def _model(results: Results) -> str | None:
    return next(iter(results.models), None)


def _thresholds(e: Evaluation) -> str:
    limits = e.thresholds
    return f"Thresholds: accept at {limits.accept_at}, reject at {limits.reject_at}"


def _counts(e: Evaluation) -> str:
    total = e.matches + e.non_matches
    merges, missed = len(e.false_merges), len(e.missed_matches)
    count = len(str(max(e.accepted, e.rejected, e.deferred)))
    wrong = len(str(max(merges, missed)))
    lines = [
        f"{name:<8}  {number:>{count}}   {kind:<14}  {errors:>{wrong}}   "
        f"{_rate(errors, number)}"
        for name, number, kind, errors in (
            ("Accepted", e.accepted, "false merges", merges),
            ("Rejected", e.rejected, "missed matches", missed),
        )
    ]
    lines.append(f"Deferred  {e.deferred:>{count}}   {_percent(e.deferred, total)}")
    if e.non_matches:
        share = _percent(merges, e.non_matches)
        lines += ["", f"Non-matches accepted: {merges} of {e.non_matches}, {share}"]
    return "\n".join(lines)


def _percent(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}%"


def _rate(errors: int, total: int) -> str:
    limit = upper_limit(errors, total)
    if limit is None:
        return "no pairs to check"
    # Rounded up, so that it never claims more than was shown.
    most = math.ceil(1000 * limit) / 10
    return f"{_percent(errors, total)} (at most {most:.1f}%)"


def _mistakes(title: str, mistakes: Sequence[Labelled]) -> str:
    lines = [f"{title}, most confident first:"]
    for pair in mistakes[:MISTAKES_SHOWN]:
        name = (
            "" if pair.id is None else f", id {json.dumps(pair.id, ensure_ascii=False)}"
        )
        lines.append(f"  line {pair.line}{name}, probability {pair.probability:.4f}")
    hidden = len(mistakes) - MISTAKES_SHOWN
    if hidden > 0:
        lines.append(f"  and {hidden} more (use --json to see them all)")
    return "\n".join(lines)


def _suggestion(s: Suggestion) -> str:
    limit = f"{100 * s.max_error:g}%"
    if s.accept_at is None or s.check is None:
        return (
            f"No threshold kept false merges to {limit} on the half of the pairs used "
            "to choose one."
        )
    verdicts = {
        Outcome.SHOWN: f"Shown: false merges are within {limit}.",
        Outcome.TOO_FEW: (
            f"Not shown: false merges may be within {limit}, but there are too few "
            "accepted pairs to be sure."
        ),
        Outcome.ABOVE: f"Not shown: false merges were above {limit}.",
    }
    return (
        f"Suggested: accept at {s.accept_at}\n"
        "Chosen on half of the pairs. On the other half:\n\n"
        f"{_counts(s.check)}\n\n{verdicts[s.outcome]}"
    )


def _figures(e: Evaluation) -> dict[str, Any]:
    merges, missed = len(e.false_merges), len(e.missed_matches)
    return {
        "accept_at": e.thresholds.accept_at,
        "reject_at": e.thresholds.reject_at,
        "matches": e.matches,
        "non_matches": e.non_matches,
        "accepted": e.accepted,
        "rejected": e.rejected,
        "deferred": e.deferred,
        "false_merges": merges,
        "false_merge_rate": merges / e.accepted if e.accepted else None,
        "false_merge_rate_at_most": upper_limit(merges, e.accepted),
        "missed_matches": missed,
        "missed_match_rate": missed / e.rejected if e.rejected else None,
        "missed_match_rate_at_most": upper_limit(missed, e.rejected),
        "f1": e.f1,
        "mistakes": [
            {
                "kind": kind,
                "line": pair.line,
                "id": pair.id,
                "probability": pair.probability,
            }
            for kind, pairs in (
                ("false_merge", e.false_merges),
                ("missed_match", e.missed_matches),
            )
            for pair in pairs
        ],
    }
