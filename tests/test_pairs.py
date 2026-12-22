import json

import pytest

from jev_cape import InputError, Pair, read_pairs

GOOD = '{"left": {"name": "A"}, "right": {"name": "B"}}'


def read_one(line):
    (result,) = read_pairs([line])
    return result


def test_valid_line():
    result = read_one(GOOD)
    assert result.number == 1
    assert result.pair == Pair({"name": "A"}, {"name": "B"})
    assert result.error is None


def test_extra_keys_stay_in_data_but_not_in_the_pair():
    line = '{"id": 7, "left": {"a": 1}, "right": {"a": 2}, "judgement": "positive"}'
    result = read_one(line)
    assert result.data == json.loads(line)
    assert result.pair == Pair({"a": 1}, {"a": 2})


def test_attribute_order_nulls_and_nesting_are_kept():
    result = read_one('{"left": {"z": null, "a": {"b": [1]}}, "right": {"a": "é"}}')
    assert list(result.pair.left.items()) == [("z", None), ("a", {"b": [1]})]
    assert result.pair.right == {"a": "é"}


def test_numbers_keep_their_type_and_value():
    result = read_one('{"left": {"a": 1.5, "b": -2e3, "c": 7}, "right": {"a": 0}}')
    assert repr(result.pair.left) == "{'a': 1.5, 'b': -2000.0, 'c': 7}"


def test_line_numbers_count_blank_lines_and_errors_do_not_stop_reading():
    results = list(read_pairs(["\n", GOOD, "  \r\n", "{oops", "", GOOD]))
    assert [r.number for r in results] == [2, 4, 6]
    assert [r.error is None for r in results] == [True, False, True]
    assert results[1].error.line == 4
    assert str(results[1].error).startswith("line 4: invalid JSON")


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("{oops", "invalid JSON"),
        ("[1, 2]", "not a JSON object"),
        ("null", "not a JSON object"),
        ('{"right": {"a": 1}}', "'left' is missing"),
        ('{"left": {"a": 1}}', "'right' is missing"),
        ('{"left": "x", "right": {"a": 1}}', "'left' must be an object"),
        ('{"left": {"a": 1}, "right": null}', "'right' must be an object"),
        ('{"left": {}, "right": {"a": 1}}', "'left' is empty"),
        ('{"left": {"a": NaN}, "right": {"a": 1}}', "NaN"),
        ('{"left": {"a": 1}, "right": {"a": -Infinity}}', "-Infinity"),
        ('{"left": {"a": 1e999}, "right": {"a": 1}}', "too large"),
        ('{"left": {"a": "\\ud800"}, "right": {"a": 1}}', "can't be written"),
        ("[" * 200_000, "too deep"),
        (b'{"left": "\xff"}', "UTF-8"),
    ],
)
def test_invalid_lines(line, message):
    result = read_one(line)
    assert result.pair is None
    assert message in str(result.error)


def test_data_is_kept_when_only_the_pair_is_invalid():
    result = read_one('{"left": {}, "right": {"a": 1}, "id": 7}')
    assert result.data["id"] == 7
    assert read_one("[]").data is None


def test_errors_do_not_contain_record_contents():
    for line in ('{"left": {"a": "secret"', '{"left": "secret", "right": {"a": 1}}'):
        assert "secret" not in str(read_one(line).error)


def test_reads_a_binary_file_with_a_byte_order_mark(tmp_path):
    path = tmp_path / "pairs.jsonl"
    path.write_bytes(b"\xef\xbb\xbf" + f"{GOOD}\r\n{GOOD}".encode())
    with path.open("rb") as file:
        assert [r.pair is not None for r in read_pairs(file)] == [True, True]


def test_reading_is_lazy():
    def lines():
        yield GOOD
        raise AssertionError("read too far")

    assert next(read_pairs(lines())).pair is not None


@pytest.mark.parametrize(
    "record", [{}, "x", None, {1: "a"}, {"a": float("nan")}, {"a": {1, 2}}]
)
def test_validate_rejects_unusable_records(record):
    for pair in (Pair({"a": 1}, record), Pair(record, {"a": 1})):
        with pytest.raises(InputError) as caught:
            pair.validate()
        assert caught.value.line is None


def test_valid_pair_with_an_id():
    pair = Pair({"a": 1}, {"a": 2}, id=("table", 7))
    pair.validate()
    assert pair.id == ("table", 7)
    assert Pair({"a": 1}, {"a": 2}).id is None
