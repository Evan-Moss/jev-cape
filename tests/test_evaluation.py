import json
import math
import random
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from jev_cape import InputError, Thresholds
from jev_cape.cli import main
from jev_cape.evaluation import (
    Labelled,
    Outcome,
    evaluate,
    read_results,
    suggest,
    upper_limit,
)

SPEC = Path(__file__).parent.parent / "docs" / "spec.md"
SCRIPT = Path(sys.executable).with_name("jev-cape")
MODEL = "perplexity/pplx-decider-v1.2"


def labelled(*groups):
    """Pairs from (how many, is a match, probability), numbered from line 1."""
    pairs = []
    for count, is_match, probability in groups:
        for _ in range(count):
            line = len(pairs) + 1
            pairs.append(Labelled(is_match, probability, line, f"id-{line}"))
    return pairs


def result_line(is_match=True, probability=0.99, line=1, model=MODEL, **changes):
    judgement = is_match
    if isinstance(is_match, bool):
        judgement = "positive" if is_match else "negative"
    details = {
        "line": line,
        "decision": "ignored",
        "probability": probability,
        "reason": "refusal" if probability is None else "threshold",
        "accept_at": 0.95,
        "reject_at": 0.05,
        "model": model,
    } | changes
    return json.dumps({"id": f"id-{line}", "judgement": judgement, "jev_cape": details})


# The upper limit


@pytest.mark.parametrize(
    ("errors", "total", "expected"),
    [
        (0, 1, 0.95),
        (0, 10, 0.2589),
        (0, 100, 0.0295),
        (0, 299, 0.00997),
        (1, 10, 0.3942),
        (10, 10, 1.0),
    ],
)
def test_upper_limit_known_values(errors, total, expected):
    assert upper_limit(errors, total) == pytest.approx(expected, abs=5e-5)


@pytest.mark.parametrize("total", [1, 7, 100, 1000])
def test_upper_limit_with_no_errors_matches_the_formula(total):
    assert upper_limit(0, total) == pytest.approx(1 - 0.05 ** (1 / total), rel=1e-9)


@pytest.mark.parametrize(
    ("errors", "total"), [(1, 2), (2, 320), (3, 560), (49, 50), (150, 300), (30, 900)]
)
def test_upper_limit_leaves_exactly_five_percent(errors, total):
    """Checked with whole-number arithmetic, which shares nothing with the code."""
    rate = Fraction(upper_limit(errors, total)).limit_denominator(10**9)
    chance = sum(
        math.comb(total, k) * rate**k * (1 - rate) ** (total - k)
        for k in range(errors + 1)
    )
    assert float(chance) == pytest.approx(0.05, abs=1e-5)


def test_299_accepted_pairs_are_needed_to_show_one_percent():
    assert upper_limit(0, 298) > 0.01 >= upper_limit(0, 299)


def test_upper_limit_without_pairs_and_with_very_many():
    assert upper_limit(0, 0) is None
    assert 0.1 < upper_limit(100_000, 1_000_000) < 0.101


# Evaluating


def test_counts_worked_out_by_hand():
    result = evaluate(
        labelled(
            (4, True, 0.99),
            (1, False, 0.97),
            (1, True, 0.95),
            (2, True, 0.7),
            (1, False, 0.5),
            (1, True, 0.3),
            (1, True, 0.05),
            (5, False, 0.01),
            (1, True, None),
            (1, False, None),
        ),
        Thresholds(),
    )
    assert (result.matches, result.non_matches) == (10, 8)
    assert (result.accepted, result.rejected, result.deferred) == (6, 6, 6)
    assert [pair.line for pair in result.false_merges] == [5]
    assert [pair.line for pair in result.missed_matches] == [11]
    # At 0.5: 7 of 10 matches found, and 2 non-matches claimed.
    assert result.f1 == pytest.approx(2 * 7 / (2 * 7 + 2 + 3))


@pytest.mark.parametrize(
    ("probability", "expected"),
    [
        (0.8, (1, 0, 0)),
        (math.nextafter(0.8, 0), (0, 0, 1)),
        (0.2, (0, 1, 0)),
        (math.nextafter(0.2, 1), (0, 0, 1)),
    ],
)
def test_thresholds_include_their_own_value(probability, expected):
    result = evaluate(labelled((1, True, probability)), Thresholds(0.8, 0.2))
    assert (result.accepted, result.rejected, result.deferred) == expected


def test_mistakes_are_sorted_with_the_most_confident_first():
    pairs = labelled(
        (1, False, 0.96),
        (1, False, 1.0),
        (1, False, 0.98),
        (1, True, 0.04),
        (1, True, 0),
        (1, True, 0.02),
    )
    result = evaluate(pairs, Thresholds())
    assert [pair.probability for pair in result.false_merges] == [1.0, 0.98, 0.96]
    assert [pair.probability for pair in result.missed_matches] == [0, 0.02, 0.04]


def test_f1_without_anything_to_find():
    assert evaluate(labelled((3, False, 0.1)), Thresholds()).f1 is None
    assert evaluate(labelled((3, False, 0.9)), Thresholds()).f1 == 0
    assert evaluate([], Thresholds()).f1 is None


# Suggesting


def test_a_clean_split_is_shown():
    pairs = labelled((700, True, 0.9), (700, False, 0.6))
    result = suggest(pairs, Thresholds(), 0.01)
    assert result.outcome is Outcome.SHOWN
    assert result.accept_at == 0.9
    assert result.check.thresholds == Thresholds(0.9, 0.05)
    assert result.check.false_merges == []
    # The check uses only the half that the threshold wasn't chosen on.
    assert result.check.matches + result.check.non_matches == 700


def test_too_few_pairs_are_not_shown():
    result = suggest(labelled((100, True, 0.9), (100, False, 0.6)), Thresholds(), 0.01)
    assert (result.outcome, result.accept_at) == (Outcome.TOO_FEW, 0.9)


def test_no_accepted_pairs_in_the_check_half():
    # Whichever half each pair falls in, only one of them can be accepted.
    pairs = labelled((1, True, 0.9), (1, False, 0.1))
    outcomes = {
        suggest(order, Thresholds(), 0.01).outcome for order in (pairs, pairs[::-1])
    }
    assert outcomes == {Outcome.TOO_FEW, Outcome.NONE_FOUND}


def test_nothing_found_when_non_matches_score_highest():
    pairs = labelled((50, True, 0.6), (50, False, 0.99))
    result = suggest(pairs, Thresholds(), 0.01)
    assert (result.outcome, result.accept_at) == (Outcome.NONE_FOUND, None)
    assert result.check is None


def test_above_the_limit_on_the_other_half():
    """Put every non-match in the half used for checking."""
    order = list(range(400))
    random.Random(0).shuffle(order)
    checked = set(order[200:])
    pairs = [Labelled(n not in checked or n % 2 == 0, 0.9, n) for n in range(400)]
    result = suggest(pairs, Thresholds(), 0.01)
    assert (result.outcome, result.accept_at) == (Outcome.ABOVE, 0.9)


def test_ties_are_accepted_or_not_together():
    pairs = labelled((200, True, 0.9), (200, False, 0.9), (400, True, 0.95))
    assert suggest(pairs, Thresholds(), 0.01).accept_at == 0.95


def test_the_lowest_threshold_within_the_limit_is_used():
    # About 1 in 11 of the pairs from 0.7 up are non-matches.
    pairs = labelled((1000, True, 0.8), (100, False, 0.7), (1000, False, 0.6))
    assert suggest(pairs, Thresholds(), 0.2).accept_at == 0.7
    assert suggest(pairs, Thresholds(), 0.02).accept_at == 0.8


@pytest.mark.parametrize(
    ("probability", "accept_at"),
    [(0.91234567, 0.9124), (0.9123, 0.9123), (0.57, 0.57), (0.99999, 1.0), (1, 1.0)],
)
def test_suggestions_are_rounded_up_and_still_accept(probability, accept_at):
    """Round up only as far as leaves something to accept."""
    pairs = labelled((50, True, probability), (50, True, 1), (100, False, 0.1))
    assert suggest(pairs, Thresholds(), 0.01).accept_at == accept_at


def test_never_suggests_below_a_half_or_below_reject_at():
    pairs = labelled((100, True, 0.3), (100, True, 0.7), (100, True, 0.9))
    assert suggest(pairs, Thresholds(), 0.01).accept_at == 0.7
    assert suggest(pairs, Thresholds(0.95, 0.8), 0.01).accept_at == 0.9


def test_refusals_never_affect_a_suggestion():
    pairs = labelled((100, True, 0.9), (100, False, None))
    result = suggest(pairs, Thresholds(), 0.01)
    assert result.accept_at == 0.9
    assert result.check.deferred == result.check.non_matches


def test_suggestions_are_repeatable():
    chance = random.Random(1)
    pairs = [Labelled(chance.random() < 0.5, chance.random()) for _ in range(500)]
    assert suggest(pairs, Thresholds(), 0.3) == suggest(pairs, Thresholds(), 0.3)


@pytest.mark.parametrize("max_error", [0, -0.1, 0.5, 1, float("nan")])
def test_invalid_max_error(max_error):
    with pytest.raises(ValueError, match="maximum error"):
        suggest(labelled((2, True, 0.9)), Thresholds(), max_error)


def test_a_limit_is_rarely_shown_when_it_is_not_true():
    chance = random.Random(2)
    wrongly_shown = 0
    for _ in range(300):
        # 6% of the accepted pairs are non-matches in the long run, not 5%.
        pairs = [Labelled(chance.random() > 0.06, 0.9) for _ in range(400)]
        outcome = suggest(pairs, Thresholds(), 0.05).outcome
        wrongly_shown += outcome is Outcome.SHOWN
    assert wrongly_shown / 300 < 0.05


# Reading results


def test_reads_labels_and_skips_the_rest():
    lines = [
        result_line(True, 0.99, 1),
        "\n",
        result_line(False, 0.01, 2),
        result_line(True, None, 3),
        result_line("unsure", 0.5, 4),
        result_line("no_judgement", 0.5, 5),
        result_line(None, 0.5, 6),
        '{"jev_cape": {"line": 7, "error": {"type": "x", "message": "y"}}}',
    ]
    results = read_results(lines)
    assert results.labelled == [
        Labelled(True, 0.99, 1, "id-1"),
        Labelled(False, 0.01, 2, "id-2"),
        Labelled(True, None, 3, "id-3"),
    ]
    assert (results.unlabelled, results.failed) == (3, 1)
    assert results.models == {MODEL}
    assert results.thresholds == {Thresholds()}


def test_a_missing_judgement_or_id_is_allowed():
    data = json.loads(result_line())
    del data["judgement"], data["id"]
    assert read_results([json.dumps(data)]).unlabelled == 1
    data["judgement"] = "positive"
    assert read_results([json.dumps(data)]).labelled == [Labelled(True, 0.99, 1)]


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("{oops", "invalid JSON"),
        ("[]", "not a JSON object"),
        ('{"left": {"a": 1}, "right": {"a": 1}}', "isn't a result"),
        ('{"jev_cape": "x"}', "isn't a result"),
        (result_line("yes"), "'judgement' must be"),
        (result_line(1), "'judgement' must be"),
        (result_line([]), "'judgement' must be"),
        (result_line("positive", True), "damaged"),
        (result_line("positive", "0.9"), "damaged"),
        (result_line("positive", 1.5), "damaged"),
        (result_line("positive", None, reason="threshold"), "damaged"),
        (result_line("positive", accept_at=None), "damaged"),
        (result_line("positive", accept_at=2), "damaged"),
        ('{"judgement": "positive", "jev_cape": {}}', "damaged"),
    ],
)
def test_bad_lines_give_their_number(line, message):
    with pytest.raises(InputError, match=message) as caught:
        read_results([result_line(), line])
    assert caught.value.line == 2


# The command


def write(lines, name="results.jsonl"):
    Path(name).write_text("\n".join(lines), "utf-8")
    return name


def lines_for(*groups, **settings):
    return [
        result_line(pair.is_match, pair.probability, pair.line, **settings)
        for pair in labelled(*groups)
    ]


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)


def run(capfdbinary, *args):
    status = main(["evaluate", *args])
    out, err = capfdbinary.readouterr()
    return status, out.decode(), err.decode()


SPEC_EXAMPLE = (
    (318, True, 0.99),
    (2, False, 0.97),
    (67, True, 0.8),
    (18, False, 0.6),
    (12, True, 0.3),
    (23, False, 0.2),
    (3, True, 0.02),
    (557, False, 0.01),
)


def test_report_matches_the_spec(capfdbinary):
    expected = re.search(
        r"```text\n(1000 labelled.*?)\n```", SPEC.read_text("utf-8"), re.S
    )[1]
    status, out, err = run(capfdbinary, write(lines_for(*SPEC_EXAMPLE)))
    assert (status, err) == (0, "")
    assert out.startswith(expected + "\n\nFalse merges, most confident first:\n")
    assert '  line 319, id "id-319", probability 0.9700\n' in out
    assert "Missed matches, most confident first:\n  line 441," in out
    assert "depends on the mix of pairs" in out
    assert "Suggested" not in out


def test_other_thresholds_can_be_tried(capfdbinary):
    path = write(lines_for(*SPEC_EXAMPLE))
    _, out, _ = run(capfdbinary, path, "--accept-at", "0.98")
    assert "Thresholds: accept at 0.98, reject at 0.05" in out
    assert "Accepted  318   false merges    0   0.0% (at most 1.0%)" in out
    _, out, _ = run(capfdbinary, path, "--reject-at", "0")
    assert "Rejected    0   missed matches  0   no pairs to check" in out


def test_skipped_lines_are_counted(capfdbinary):
    failed = '{"jev_cape": {"line": 9, "error": {"type": "x", "message": "y"}}}'
    lines = [*lines_for((1, True, 0.99), (1, False, 0)), result_line("unsure"), failed]
    _, out, _ = run(capfdbinary, write(lines))
    assert "2 labelled pairs (1 matches, 1 non-matches)" in out
    assert "Skipped: 1 without an answer, 1 that failed" in out


def test_long_lists_of_mistakes_are_cut_short(capfdbinary):
    path = write(lines_for((25, False, 0.99), (20, True, 0.01)))
    _, out, _ = run(capfdbinary, path)
    assert out.count("probability 0.99") == 20
    assert "  and 5 more (use --json to see them all)" in out
    assert out.count("more (use --json") == 1
    _, out, _ = run(capfdbinary, path, "--json")
    assert len(json.loads(out)["mistakes"]) == 45


@pytest.mark.parametrize(
    ("groups", "message"),
    [
        (((700, True, 0.9), (700, False, 0.1)), "Shown: false merges are within 1%."),
        (((50, True, 0.9), (50, False, 0.1)), "too few accepted pairs to be sure"),
        (((50, True, 0.1), (50, False, 0.9)), "No threshold kept false merges to 1%"),
    ],
)
def test_suggestions_in_the_report(capfdbinary, groups, message):
    path = write(lines_for(*groups))
    status, out, _ = run(capfdbinary, path, "--max-error", "0.01")
    assert status == 0
    assert message in out
    assert ("Suggested: accept at 0.9\n" in out) == ("No threshold" not in out)


def test_suggestion_above_the_limit_in_the_report(capfdbinary):
    order = list(range(400))
    random.Random(0).shuffle(order)
    checked = set(order[200:])
    lines = [
        result_line(n not in checked or n % 2 == 0, 0.9, n + 1) for n in range(400)
    ]
    _, out, _ = run(capfdbinary, write(lines), "--max-error", "0.025")
    assert "Not shown: false merges were above 2.5%." in out


def test_json_output(capfdbinary):
    path = write(lines_for((400, True, 0.96), (1, False, 0.97), (400, False, 0.01)))
    status, out, _ = run(capfdbinary, path, "--json", "--max-error", "0.1")
    data = json.loads(out)
    assert status == 0
    assert data["model"] == MODEL
    assert (data["accepted"], data["false_merges"]) == (401, 1)
    assert data["false_merge_rate"] == pytest.approx(1 / 401)
    assert data["false_merge_rate_at_most"] == pytest.approx(upper_limit(1, 401))
    assert data["mistakes"] == [
        {"kind": "false_merge", "line": 401, "id": "id-401", "probability": 0.97}
    ]
    assert data["suggestion"]["outcome"] == "shown"
    assert data["suggestion"]["accept_at"] == 0.96
    assert data["suggestion"]["check"]["accept_at"] == 0.96


def test_json_without_rates_or_a_suggestion(capfdbinary):
    _, out, _ = run(capfdbinary, write(lines_for((1, True, 0.5))), "--json")
    data = json.loads(out)
    assert data["false_merge_rate"] is None
    assert data["false_merge_rate_at_most"] is None
    assert data["suggestion"] is None


def test_json_when_nothing_is_found(capfdbinary):
    path = write(lines_for((9, False, 0.9), (9, True, 0.1)))
    _, out, _ = run(capfdbinary, path, "--json", "--max-error", "0.01")
    suggestion = json.loads(out)["suggestion"]
    assert (suggestion["outcome"], suggestion["check"]) == ("none_found", None)


def test_only_one_kind_of_answer(capfdbinary):
    matches = write(lines_for((5, True, 0.99)))
    _, out, _ = run(capfdbinary, matches)
    assert "false merges can't be measured" in out
    status, _, err = run(capfdbinary, matches, "--max-error", "0.01")
    assert status == 2
    assert "needs some known non-matches" in err
    _, out, _ = run(capfdbinary, write(lines_for((5, False, 0.01))))
    assert "F1 with a single cut-off at 0.5: not available" in out


def test_results_without_a_model_name(capfdbinary):
    _, out, _ = run(capfdbinary, write(lines_for((1, True, 0.99), model=None)))
    assert out.startswith("1 labelled pairs (1 matches, 0 non-matches)\n")


def test_different_thresholds_need_both_flags(capfdbinary):
    path = write([result_line(), result_line(line=2, accept_at=0.9)])
    for flags in ([], ["--accept-at=0.9"], ["--reject-at=0.1"]):
        status, _, err = run(capfdbinary, path, *flags)
        assert status == 2
        assert "give both --accept-at and --reject-at" in err
    assert run(capfdbinary, path, "--accept-at=0.9", "--reject-at=0")[0] == 0


@pytest.mark.parametrize(
    ("lines", "args", "message"),
    [
        ([], [], "no pairs with an answer"),
        ([result_line("unsure")], [], "no pairs with an answer"),
        ([result_line(), "{oops"], [], "line 2: invalid JSON"),
        ([result_line(), result_line(model="b")], [], "than one model: b, perpl"),
        ([result_line()], ["--accept-at=2"], "reject_at <= accept_at"),
        ([result_line(), result_line(False)], ["--max-error=1"], "maximum error"),
    ],
)
def test_bad_input_and_settings(capfdbinary, lines, args, message):
    status, out, err = run(capfdbinary, write(lines), *args)
    assert (status, out) == (2, "")
    assert message in err


@pytest.mark.parametrize("path", ["nope.jsonl", "."])
def test_unreadable_input(capfdbinary, path):
    status, _, err = run(capfdbinary, path)
    assert status == 2
    assert f"can't read {path}" in err


def test_an_error_while_reading(capfdbinary):
    path = "/proc/self/mem"  # Opens, but its first bytes can't be read.
    if not Path(path).exists():
        pytest.skip(f"needs {path}")
    status, _, err = run(capfdbinary, path)
    assert status == 2
    assert f"can't read {path}" in err


def test_closed_pipe_is_not_an_error():
    path = write(lines_for((20_000, False, 0.99)))
    process = subprocess.Popen(
        [SCRIPT, "evaluate", path, "--json"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    process.stdout.read(1)
    process.stdout.close()
    assert process.wait(30) == 0
    assert process.stderr.read() == b""
    process.stderr.close()


def test_records_and_odd_ids_in_the_report(capfdbinary):
    data = json.loads(result_line(False, 0.99))
    data |= {"id": "é\n\ud800", "left": {"n": "PRIVATE"}, "right": {"n": "PRIVATE"}}
    _, out, _ = run(capfdbinary, write([json.dumps(data)]))
    assert 'id "é\\n\\ud800"' in out
    assert "PRIVATE" not in out


def test_judge_output_can_be_evaluated(capfdbinary):
    pairs = [
        {"left": {"n": 1}, "right": {"n": 1}, "judgement": judgement}
        for judgement in ("positive", "negative", "negative")
    ]
    write([json.dumps(pair) for pair in pairs], "pairs.jsonl")
    Path("c.toml").write_text(
        'backend = "f"\n[backends.f]\nclass = "jev_cape.testing:FakeBackend"\n'
        "options = { replies = [0.99, 0.98, 0.01] }"
    )
    for flags in ([], ["--include-records"]):
        judge = ["judge", "pairs.jsonl", "--config=c.toml", "--output=r.jsonl"]
        assert main([*judge, *flags]) == 0
        _, out, _ = run(capfdbinary, "r.jsonl")
        assert "Accepted  2   false merges    1   50.0%" in out
        assert "  line 2, probability 0.9800" in out
