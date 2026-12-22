"""Settings for the command line, from flags and an optional TOML file."""

import importlib
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jev_cape.backends import Backend
from jev_cape.errors import JevCapeError
from jev_cape.judge import Judge, Thresholds
from jev_cape.serialisers import json_object, record_lines
from jev_cape.system_one import SystemOneBackend

SERIALISERS = {"record_lines": record_lines, "json_object": json_object}
DEFAULT_CONCURRENCY = 8

_NUMBER = (int, float)
_FILE_KEYS = {
    "backend": str,
    "serialiser": str,
    "concurrency": int,
    "thresholds": dict,
    "backends": dict,
}
_THRESHOLD_KEYS = {"accept_at": _NUMBER, "reject_at": _NUMBER}
_SERVER_KEYS = {
    "url": str,
    "model": str,
    "api_key_env": str,
    "headers": dict,
    "extra_body": dict,
    "timeout": _NUMBER,
    "max_attempts": int,
    "requests_per_minute": _NUMBER,
    "max_rate_limited": int,
}
_CLASS_KEYS = {"class": str, "options": dict}
_TYPE_NAMES = {str: "text", int: "a whole number", dict: "a table", _NUMBER: "a number"}


class ConfigError(JevCapeError):
    """The flags or the configuration file can't be used."""


@dataclass(frozen=True)
class Flags:
    """Settings given on the command line. None means not given."""

    backend: str | None = None
    url: str | None = None
    model: str | None = None
    api_key_env: str | None = None
    requests_per_minute: float | None = None
    serialiser: str | None = None
    accept_at: float | None = None
    reject_at: float | None = None
    concurrency: int | None = None


@dataclass(frozen=True)
class File:
    """The checked contents of a configuration file."""

    backend: str | None = None
    serialiser: str | None = None
    concurrency: int | None = None
    thresholds: Mapping[str, float] = field(default_factory=dict)
    backends: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


def load_file(path: str) -> File:
    try:
        data = tomllib.loads(Path(path).read_text("utf-8"))
    except OSError as error:
        raise ConfigError(f"can't read {path}: {error.strerror}") from None
    except ValueError as error:
        raise ConfigError(f"{path} isn't valid TOML: {error}") from None
    _check(data, _FILE_KEYS, path)
    _check(data.get("thresholds", {}), _THRESHOLD_KEYS, "[thresholds]")
    for name, settings in data.get("backends", {}).items():
        where = f"[backends.{name}]"
        if not isinstance(settings, dict):
            raise ConfigError(f"{where} must be a table")
        _check(settings, _CLASS_KEYS if "class" in settings else _SERVER_KEYS, where)
        for header, value in settings.get("headers", {}).items():
            if not isinstance(value, str):
                raise ConfigError(f"{where}: header {header} must be text")
    return File(**data)


def build(flags: Flags, file: File) -> tuple[Judge, int]:
    """Make the judge, and return it with the concurrency to use."""
    concurrency = _first(flags.concurrency, file.concurrency, DEFAULT_CONCURRENCY)
    if concurrency < 1:
        raise ConfigError("concurrency must be at least 1")
    name = _first(flags.serialiser, file.serialiser, "record_lines")
    if name not in SERIALISERS:
        choices = ", ".join(SERIALISERS)
        raise ConfigError(f"unknown serialiser '{name}' (choose from: {choices})")
    limits = {**file.thresholds, **_given(flags, "accept_at", "reject_at")}
    try:
        thresholds = Thresholds(**limits)
    except ValueError as error:
        raise ConfigError(str(error)) from None
    # Last, because a custom backend can do anything when it is created.
    backend = _build_backend(flags, file)
    judge = Judge(backend, serialiser=SERIALISERS[name], thresholds=thresholds)
    return judge, concurrency


def _build_backend(flags: Flags, file: File) -> Backend:
    overrides = _given(flags, "url", "model", "api_key_env", "requests_per_minute")
    if flags.url is not None:
        # A backend in the file may name a key that is meant for another server.
        if flags.backend is not None:
            raise ConfigError("use --url or --backend, not both")
        name = None
    else:
        name = _first(flags.backend, file.backend)
    if name is None:
        settings: Mapping[str, Any] = {}
    elif name in file.backends:
        settings = file.backends[name]
    else:
        known = ", ".join(file.backends) or "none"
        raise ConfigError(f"no backend '{name}' in the config file (it has: {known})")

    if "class" in settings:
        if overrides:
            flag = "--" + next(iter(overrides)).replace("_", "-")
            raise ConfigError(f"{flag} can't be used with '{name}', a custom class")
        return _load_class(settings["class"], settings.get("options", {}))
    try:
        return SystemOneBackend(**{**settings, **overrides})
    except (ValueError, JevCapeError) as error:
        raise ConfigError(str(error)) from None


def _load_class(path: str, options: Mapping[str, Any]) -> Backend:
    module_name, _, class_name = path.partition(":")
    if not module_name or not class_name:
        raise ConfigError(f"class '{path}' must look like 'package.module:Class'")
    try:
        backend_class = getattr(importlib.import_module(module_name), class_name)
    except (ImportError, AttributeError) as error:
        raise ConfigError(f"can't load class '{path}': {error}") from None
    try:
        backend = backend_class(**options)
    except Exception as error:
        name = type(error).__name__
        raise ConfigError(f"can't create '{path}': {name}: {error}") from error
    for method in ("ask", "aclose"):
        if not callable(getattr(backend, method, None)):
            raise ConfigError(f"'{path}' isn't a backend: it has no {method} method")
    return backend


def _check(table: Mapping[str, Any], allowed: Mapping[str, Any], where: str) -> None:
    for key, value in table.items():
        if key not in allowed:
            raise ConfigError(f"{where}: unknown setting '{key}'")
        expected = allowed[key]
        # In Python, True and False also count as whole numbers.
        if not isinstance(value, expected) or isinstance(value, bool):
            raise ConfigError(f"{where}: '{key}' must be {_TYPE_NAMES[expected]}")


def _given(flags: Flags, *names: str) -> dict[str, Any]:
    values = {name: getattr(flags, name) for name in names}
    return {name: value for name, value in values.items() if value is not None}


def _first(*values: Any) -> Any:
    return next((value for value in values if value is not None), None)
