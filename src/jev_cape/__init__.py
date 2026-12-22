"""Judge whether two records describe the same entity, using decision models."""

from importlib.metadata import version

from jev_cape.backends import DEFAULT_QUESTION, Answer, Backend, Question
from jev_cape.errors import (
    BackendError,
    FatalBackendError,
    InputError,
    JevCapeError,
    RateLimitError,
    ResponseError,
)
from jev_cape.judge import Decision, Judge, Judged, Reason, Result, Thresholds
from jev_cape.pairs import Pair, PairLine, read_pairs
from jev_cape.serialisers import Serialiser, json_object, record_lines
from jev_cape.system_one import SystemOneBackend

__all__ = [
    "DEFAULT_QUESTION",
    "Answer",
    "Backend",
    "BackendError",
    "Decision",
    "FatalBackendError",
    "InputError",
    "JevCapeError",
    "Judge",
    "Judged",
    "Pair",
    "PairLine",
    "Question",
    "RateLimitError",
    "Reason",
    "ResponseError",
    "Result",
    "Serialiser",
    "SystemOneBackend",
    "Thresholds",
    "json_object",
    "read_pairs",
    "record_lines",
]

__version__ = version("jev-cape")
