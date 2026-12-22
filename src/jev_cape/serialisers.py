"""Turn a pair of records into the text a decision model reads."""

import json
from collections.abc import Mapping
from typing import Any, Protocol


class Serialiser(Protocol):
    """Any callable that turns two records into one string."""

    def __call__(self, left: Mapping[str, Any], right: Mapping[str, Any]) -> str: ...


def record_lines(left: Mapping[str, Any], right: Mapping[str, Any]) -> str:
    """The paper's default format: one `name: <JSON value>` line per attribute."""
    return (
        f"Record A:\n{_attribute_lines(left)}\n\nRecord B:\n{_attribute_lines(right)}"
    )


def json_object(left: Mapping[str, Any], right: Mapping[str, Any]) -> str:
    """Both records as one JSON object, with keys `record_a` and `record_b`."""
    return _to_json({"record_a": dict(left), "record_b": dict(right)})


def _attribute_lines(record: Mapping[str, Any]) -> str:
    return "\n".join(
        f"{_attribute_name(name)}: {_to_json(value)}" for name, value in record.items()
    )


def _attribute_name(name: str) -> str:
    # A line break in a name could imitate another attribute or record. Escaping to
    # ASCII also covers Unicode line breaks such as U+2028.
    if name and name.splitlines() != [name]:
        return json.dumps(name)
    return name


def _to_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)
