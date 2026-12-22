"""The HTTP backend for servers that speak the System One request format."""

import asyncio
import json
import math
import os
import random
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Self

import httpx

from jev_cape.backends import Answer, Question
from jev_cape.errors import BackendError, FatalBackendError, ResponseError

OPENROUTER_URL = "https://openrouter.ai/api/v1/systemone"
OPENROUTER_MODEL = "perplexity/pplx-decider-v1.3:free"
TYPESAFE_URL = "https://api.typesafe.ai/v1/systemone"

_QUESTION_NAME = "match"
_MAX_WAIT = 60.0
_OWN_FIELDS = {"model", "state", "questions"}
# These would fail every request in the same way, so a batch should stop.
_FATAL_HINTS = {
    401: "check the API key",
    402: "check the account's credit",
    403: "check what the API key may do",
    404: "check the URL and model",
}

# Replaced in tests.
_sleep = asyncio.sleep
_now = time.monotonic


class SystemOneBackend:
    """Asks a System One server over HTTP.

    `api_key_env` names the environment variable that holds the API key, which is read
    once, here. Leave it as None for servers that need no key. `timeout` is in seconds
    and applies to each attempt. `requests_per_minute` spaces requests evenly, counting
    retries. `transport` replaces the network layer, for tests.
    """

    def __init__(
        self,
        url: str,
        model: str,
        *,
        api_key_env: str | None = None,
        headers: Mapping[str, str] | None = None,
        extra_body: Mapping[str, Any] | None = None,
        timeout: float = 60.0,
        max_attempts: int = 3,
        requests_per_minute: float | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        _check_url(url)
        if not model:
            raise ValueError("model must not be empty")
        if not (timeout > 0 and math.isfinite(timeout)):
            raise ValueError("timeout must be a positive number of seconds")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if requests_per_minute is not None and not (
            requests_per_minute > 0 and math.isfinite(requests_per_minute)
        ):
            raise ValueError("requests_per_minute must be a positive number")
        extra_body = dict(extra_body or {})
        if clash := _OWN_FIELDS & extra_body.keys():
            raise ValueError(f"extra_body can't set {', '.join(sorted(clash))}")

        self.url = url
        self.model = model
        self.timeout = timeout
        self.max_attempts = max_attempts
        self._extra_body = extra_body
        self._interval = 60 / requests_per_minute if requests_per_minute else 0.0
        self._next_start = -math.inf
        all_headers = httpx.Headers(headers)
        all_headers["Content-Type"] = "application/json"
        if api_key_env is not None:
            all_headers["Authorization"] = f"Bearer {_read_key(api_key_env)}"
        self._client = httpx.AsyncClient(
            headers=all_headers,
            # `ask` limits the whole attempt, and callers limit concurrency.
            timeout=None,
            limits=httpx.Limits(max_connections=None),
            # Following a redirect could send records somewhere unexpected.
            follow_redirects=False,
            transport=transport,
        )

    @classmethod
    def openrouter(
        cls,
        model: str = OPENROUTER_MODEL,
        *,
        url: str = OPENROUTER_URL,
        api_key_env: str | None = "OPENROUTER_API_KEY",
        **settings: Any,
    ) -> Self:
        """Use OpenRouter. The default model is free, with a daily request limit."""
        return cls(url, model, api_key_env=api_key_env, **settings)

    @classmethod
    def typesafe(
        cls,
        model: str,
        *,
        url: str = TYPESAFE_URL,
        api_key_env: str | None = "TYPESAFE_API_KEY",
        **settings: Any,
    ) -> Self:
        """Use TypeSafe directly. Prefer an exact model version to an alias."""
        return cls(url, model, api_key_env=api_key_env, **settings)

    async def ask(self, state: str, question: Question) -> Answer:
        body = json.dumps(self._request(state, question), allow_nan=False).encode()
        for attempt in range(1, self.max_attempts + 1):
            retry_after = None
            await self._wait_for_turn()
            # Messages leave out the server's own text, which could quote the records.
            try:
                async with asyncio.timeout(self.timeout):
                    response = await self._client.post(self.url, content=body)
            except TimeoutError:
                failure = "the request timed out"
            except httpx.RequestError as error:
                failure = f"the request failed ({type(error).__name__})"
            else:
                status = response.status_code
                if status == 200:
                    return _read_answer(response)
                failure = f"the server returned HTTP {status}"
                if status in _FATAL_HINTS:
                    raise FatalBackendError(f"{failure}: {_FATAL_HINTS[status]}")
                if status not in (408, 429) and status < 500:
                    raise BackendError(failure)
                retry_after = response.headers.get("Retry-After")
            if attempt < self.max_attempts:
                await _sleep(_wait_time(attempt, retry_after))
        raise BackendError(f"{failure} (attempts: {self.max_attempts})")

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _wait_for_turn(self) -> None:
        if not self._interval:
            return
        now = _now()
        start = max(now, self._next_start)
        # Taken before waiting, so that concurrent calls get different turns.
        self._next_start = start + self._interval
        if start > now:
            await _sleep(start - now)

    def _request(self, state: str, question: Question) -> dict[str, Any]:
        return {
            **self._extra_body,
            "model": self.model,
            "state": state,
            "questions": {
                _QUESTION_NAME: {
                    "type": "noul",
                    "instructions": question.instructions,
                    "criteria": {
                        "true": question.if_true,
                        "false": question.if_false,
                    },
                }
            },
        }


def _check_url(url: str) -> None:
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL:
        parsed = None
    if parsed is None or parsed.scheme not in ("http", "https") or not parsed.host:
        raise ValueError("url must be a full http:// or https:// address")


def _read_key(name: str) -> str:
    key = os.environ.get(name, "").strip()
    if not key:
        raise FatalBackendError(f"the environment variable {name} is not set")
    if not (key.isascii() and key.isprintable()):
        raise FatalBackendError(f"{name} contains characters an API key can't have")
    return key


def _read_answer(response: httpx.Response) -> Answer:
    try:
        data = response.json()
    except (ValueError, RecursionError):
        raise ResponseError("the server's response isn't valid JSON") from None
    data = _object(data)
    answer = _object(_object(data.get("answers")).get(_QUESTION_NAME))
    refused = answer.get("type") == "refusal"
    if not refused and answer.get("type") != "noul":
        raise ResponseError("the server's response has no yes/no answer")
    usage = _object(data.get("usage"))
    model = data.get("model")
    return Answer(
        probability=None if refused else answer.get("noul"),
        refused=refused,
        model=model if isinstance(model, str) else None,
        input_tokens=_count(usage.get("input_tokens")),
        output_tokens=_count(usage.get("output_tokens")),
        cost=_amount(usage.get("cost")),
    )


def _object(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _amount(value: object) -> float | None:
    if type(value) in (int, float) and math.isfinite(value) and value >= 0:
        return value
    return None


def _wait_time(attempt: int, retry_after: str | None) -> float:
    """Seconds to wait after a failed attempt: as the server asks, or 1, 2, 4, ...

    The jitter, down to half the wait, stops many requests retrying in step.
    """
    asked = _parse_retry_after(retry_after)
    if asked is not None:
        return min(asked, _MAX_WAIT)
    return min(2.0 ** (attempt - 1), _MAX_WAIT) * random.uniform(0.5, 1)


def _parse_retry_after(value: str | None) -> float | None:
    """Read a Retry-After header, which is a number of seconds or a date."""
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            date = parsedate_to_datetime(value)
        except ValueError:
            return None
        if date.tzinfo is None:
            date = date.replace(tzinfo=UTC)
        return max(0.0, (date - datetime.now(UTC)).total_seconds())
    return seconds if math.isfinite(seconds) and seconds >= 0 else None
