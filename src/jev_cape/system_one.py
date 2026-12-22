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
from typing import Any

import httpx

from jev_cape.backends import Answer, Question
from jev_cape.errors import (
    BackendError,
    FatalBackendError,
    RateLimitError,
    ResponseError,
)

# These belong together: the key and model are only right for this server.
DEFAULT_URL = "https://openrouter.ai/api/v1/systemone"
DEFAULT_MODEL = "perplexity/pplx-decider-v1.3:free"
DEFAULT_API_KEY_ENV = "OPENROUTER_API_KEY"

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
    """Asks any System One server over HTTP.

    `url` is the full endpoint address. `api_key_env` names the environment variable
    that holds the API key, which is read once, here.

    The default model and key variable apply only to the default URL. For any other,
    give a model, and give `api_key_env` if the server needs a key. That way a key is
    never sent to a server it wasn't meant for.

    `timeout` is in seconds and applies to each attempt. `requests_per_minute`
    spaces requests evenly, counting retries. After `max_rate_limited` pairs in a row
    fail with HTTP 429, `RateLimitError` is raised. `transport` replaces the network
    layer, for tests.
    """

    def __init__(
        self,
        url: str = DEFAULT_URL,
        model: str | None = None,
        *,
        api_key_env: str | None = None,
        headers: Mapping[str, str] | None = None,
        extra_body: Mapping[str, Any] | None = None,
        timeout: float = 60.0,
        max_attempts: int = 3,
        requests_per_minute: float | None = None,
        max_rate_limited: int = 10,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        _check_url(url)
        if url == DEFAULT_URL:
            model = DEFAULT_MODEL if model is None else model
            api_key_env = DEFAULT_API_KEY_ENV if api_key_env is None else api_key_env
        elif model is None:
            raise ValueError("model is required when url is not the default")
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
        if max_rate_limited < 1:
            raise ValueError("max_rate_limited must be at least 1")
        extra_body = dict(extra_body or {})
        if clash := _OWN_FIELDS & extra_body.keys():
            raise ValueError(f"extra_body can't set {', '.join(sorted(clash))}")

        self.url = url
        self.model = model
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.max_rate_limited = max_rate_limited
        self._rate_limited = 0  # Pairs in a row that failed with 429.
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

    async def ask(self, state: str, question: Question) -> Answer:
        body = json.dumps(self._request(state, question), allow_nan=False).encode()
        for attempt in range(1, self.max_attempts + 1):
            retry_after = reset = status = None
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
                if status != 429:
                    self._rate_limited = 0
                if status == 200:
                    return _read_answer(response)
                failure = f"the server returned HTTP {status}"
                if status in _FATAL_HINTS:
                    raise FatalBackendError(f"{failure}: {_FATAL_HINTS[status]}")
                if status not in (408, 429) and status < 500:
                    raise BackendError(failure)
                retry_after = response.headers.get("Retry-After")
                if status == 429:
                    reset = _parse_reset(response.headers.get("X-RateLimit-Reset"))
            if retry_after is None and reset is not None:
                seconds = (reset - datetime.now(UTC)).total_seconds()
                if seconds > _MAX_WAIT:
                    break  # Such as a daily limit. Trying again soon can't work.
                if seconds > 0:
                    # The jitter stops many requests returning at the same moment.
                    retry_after = str(seconds + random.uniform(0, 1))
            if attempt < self.max_attempts:
                await _sleep(_wait_time(attempt, retry_after))
        if status == 429:
            self._rate_limited += 1
            if self._rate_limited >= self.max_rate_limited:
                raise RateLimitError(_rate_limit_message(self._rate_limited, reset))
        raise BackendError(f"{failure} (attempts: {attempt})")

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


def _parse_reset(value: str | None) -> datetime | None:
    """Read OpenRouter's X-RateLimit-Reset header, in milliseconds since 1970.

    Other servers may use seconds, or a wait. Those give a date long past, which is
    ignored.
    """
    try:
        reset = datetime.fromtimestamp(int(value or "") / 1000, UTC)
    except (ValueError, OverflowError, OSError):
        return None
    return reset if reset > datetime.now(UTC) else None


def _rate_limit_message(pairs: int, reset: datetime | None) -> str:
    message = f"rate limit reached: {pairs} pairs in a row were refused (HTTP 429). "
    if reset is not None:
        return message + f"The server says it resets at {reset:%Y-%m-%d %H:%M:%S} UTC"
    return message + (
        "The server didn't say when it resets. If it is a limit per minute, set "
        "requests per minute; if it is a daily limit, try again tomorrow"
    )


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
