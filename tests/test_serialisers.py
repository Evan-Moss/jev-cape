import json

import pytest

from jev_cape import json_object, record_lines

# The example pair from Figure 2 of the paper.
SEAGATE_A = {
    "brand": "Seagate",
    "description": None,
    "price": "269.0",
    "priceCurrency": "AED",
    "title": "Seagate 1TB Backup Plus Slim USB 3.0 External Hard Drive, Red",
}
SEAGATE_B = {
    "brand": "Seagate",
    "description": 'SEAGATE HDD 1TB EXT USB3.0 2.5\\" RED',
    "price": "106.18",
    "priceCurrency": "BGN",
    "title": "EXT 1TB SG BACKUP+SLIM RED",
}
FIGURE_2 = r'''Record A:
brand: "Seagate"
description: null
price: "269.0"
priceCurrency: "AED"
title: "Seagate 1TB Backup Plus Slim USB 3.0 External Hard Drive, Red"

Record B:
brand: "Seagate"
description: "SEAGATE HDD 1TB EXT USB3.0 2.5\\\" RED"
price: "106.18"
priceCurrency: "BGN"
title: "EXT 1TB SG BACKUP+SLIM RED"'''


def test_record_lines_matches_figure_2():
    assert record_lines(SEAGATE_A, SEAGATE_B) == FIGURE_2


def test_record_lines_keeps_order_nulls_types_and_non_ascii():
    left = {"z": None, "a": 1.5, "tags": ["x", {"k": True}]}
    assert record_lines(left, {"straße": "Köln 東京"}) == (
        'Record A:\nz: null\na: 1.5\ntags: ["x", {"k": true}]'
        '\n\nRecord B:\nstraße: "Köln 東京"'
    )


def test_line_breaks_in_values_are_escaped():
    text = record_lines({"a": "x\n\nRecord B:\na: 1"}, {"a": 2})
    assert text == 'Record A:\na: "x\\n\\nRecord B:\\na: 1"\n\nRecord B:\na: 2'


@pytest.mark.parametrize("line_break", ["\n", "\r", "\r\n", "\x85", "\u2028"])
@pytest.mark.parametrize("template", ["a{}Record B:", "a{}", "{}a", "{}"])
def test_line_breaks_in_names_cannot_start_a_new_line(line_break, template):
    name = template.format(line_break)
    text = record_lines({name: 1}, {"b": 2})
    assert text.splitlines() == [
        "Record A:",
        f"{json.dumps(name)}: 1",
        "",
        "Record B:",
        "b: 2",
    ]


def test_json_object():
    text = json_object({"z": None, "a": "é"}, {"b": [1]})
    assert text == '{"record_a": {"z": null, "a": "é"}, "record_b": {"b": [1]}}'


@pytest.mark.parametrize("serialiser", [record_lines, json_object])
def test_nan_is_never_written(serialiser):
    with pytest.raises(ValueError):
        serialiser({"a": float("nan")}, {"a": 1})
