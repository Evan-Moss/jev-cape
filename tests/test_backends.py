import json
import re
from pathlib import Path

import pytest

from jev_cape import DEFAULT_QUESTION, Answer, ResponseError

SPEC = Path(__file__).parent.parent / "docs" / "spec.md"


def test_default_question_matches_the_spec():
    block = re.search(
        r"<!-- check:request -->\n```json\n(.*?)\n```", SPEC.read_text("utf-8"), re.S
    )
    question = json.loads(block[1])["questions"]["match"]
    assert question["instructions"] == DEFAULT_QUESTION.instructions
    assert question["criteria"] == {
        "true": DEFAULT_QUESTION.if_true,
        "false": DEFAULT_QUESTION.if_false,
    }


@pytest.mark.parametrize("probability", [0, 1, 0.0, 0.5, 1.0, 5e-324])
def test_valid_probabilities(probability):
    assert Answer(probability).probability == probability


@pytest.mark.parametrize(
    "probability",
    [None, "0.9", True, False, -0.01, 1.0000001, float("nan"), float("inf"), [0.5]],
)
def test_invalid_probabilities(probability):
    with pytest.raises(ResponseError, match="from 0 to 1"):
        Answer(probability)


def test_refusal_has_no_probability():
    assert Answer(None, refused=True).probability is None
    with pytest.raises(ResponseError, match="refusal"):
        Answer(0.5, refused=True)
