"""Judge whether two records describe the same entity, using decision models."""

from importlib.metadata import version

from jev_cape.errors import (
    BackendError,
    FatalBackendError,
    InputError,
    JevCapeError,
    ResponseError,
)
from jev_cape.pairs import Pair, PairLine, read_pairs
from jev_cape.serialisers import Serialiser, json_object, record_lines

__all__ = [
    "BackendError",
    "FatalBackendError",
    "InputError",
    "JevCapeError",
    "Pair",
    "PairLine",
    "ResponseError",
    "Serialiser",
    "json_object",
    "read_pairs",
    "record_lines",
]

__version__ = version("jev-cape")
