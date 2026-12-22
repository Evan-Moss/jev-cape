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

__all__ = [
    "BackendError",
    "FatalBackendError",
    "InputError",
    "JevCapeError",
    "Pair",
    "PairLine",
    "ResponseError",
    "read_pairs",
]

__version__ = version("jev-cape")
