import asyncio
import json
import re
import threading
import traceback
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import httpx
import pytest

from jev_cape import (
    DEFAULT_QUESTION,
    Answer,
    BackendError,
    Decision,
    FatalBackendError,
    Judge,
    Question,
    RateLimitError,
    Reason,
    ResponseError,
    SystemOneBackend,
    system_one,
)

SPEC = Path(__file__).parent.parent / "docs" / "spec.md"
URL = "http://localhost:8000/v1/systemone"
KEY = "sk-very-secret"


@pytest.fixture(autouse=True)
def waits(monkeypatch):
    """Record waits between attempts instead of sleeping, and set the default key."""
    recorded = []

    async def sleep(seconds):
        recorded.append(seconds)

    monkeypatch.setattr(system_one, "_sleep", sleep)
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    return recorded


def ok(probability=0.97, **extra):
    answers = {"match": {"type": "noul", "noul": probability}}
    return httpx.Response(200, json={"model": "m-1", "answers": answers, **extra})


class Server:
    """A mocked server that gives one reply per request and records the requests."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, request):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def ask(server, state="some state", question=DEFAULT_QUESTION, **settings):
    backend = SystemOneBackend(URL, "m", transport=server.transport, **settings)
    return asyncio.run(backend.ask(state, question))


# Requests


def test_request_matches_the_spec():
    block = re.search(
        r"<!-- check:request -->\n```json\n(.*?)\n```", SPEC.read_text("utf-8"), re.S
    )
    server = Server(ok())

    async def run():
        backend = SystemOneBackend(transport=server.transport)
        async with Judge(backend) as judge:
            return await judge.judge({"name": "Acme Ltd"}, {"name": "ACME Limited"})

    assert asyncio.run(run()).decision is Decision.ACCEPT
    (request,) = server.requests
    assert json.loads(request.content) == json.loads(block[1])
    assert request.method == "POST"
    assert str(request.url) == "https://openrouter.ai/api/v1/systemone"
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    assert request.headers["Content-Type"] == "application/json"


def test_defaults_are_used_by_judge():
    backend = Judge().backend
    assert isinstance(backend, SystemOneBackend)
    assert backend.url == "https://openrouter.ai/api/v1/systemone"
    assert backend.model == "perplexity/pplx-decider-v1.3:free"


def test_model_and_key_can_be_changed_for_the_default_url(monkeypatch):
    monkeypatch.setenv("OTHER_KEY", "other")
    server = Server(ok())
    backend = SystemOneBackend(
        model="my-model", api_key_env="OTHER_KEY", transport=server.transport
    )
    asyncio.run(backend.ask("x", DEFAULT_QUESTION))
    (request,) = server.requests
    assert str(request.url) == "https://openrouter.ai/api/v1/systemone"
    assert request.headers["Authorization"] == "Bearer other"
    assert json.loads(request.content)["model"] == "my-model"


@pytest.mark.parametrize(
    "url", ["https://api.typesafe.ai/v1/systemone", "http://10.0.0.5:8000/any/path"]
)
def test_any_server_can_be_used(url, monkeypatch):
    monkeypatch.setenv("OTHER_KEY", "other")
    server = Server(ok())
    backend = SystemOneBackend(
        url, "my-model", api_key_env="OTHER_KEY", transport=server.transport
    )
    asyncio.run(backend.ask("x", DEFAULT_QUESTION))
    (request,) = server.requests
    assert str(request.url) == url
    assert request.headers["Authorization"] == "Bearer other"
    assert json.loads(request.content)["model"] == "my-model"


def test_another_url_needs_its_own_model():
    with pytest.raises(ValueError, match="model is required"):
        SystemOneBackend(URL)


def test_the_default_key_is_never_sent_to_another_server():
    server = Server(ok())
    ask(server)
    assert "Authorization" not in server.requests[0].headers


def test_custom_question_headers_and_extra_body():
    server = Server(ok())
    routing = {"only": ["perplexity"], "allow_fallbacks": False}
    ask(
        server,
        state='é "\n\u2028',
        question=Question("Same?", "Yes", "No"),
        headers={"X-Team": "data", "Authorization": "Basic abc"},
        extra_body={"provider": routing},
    )
    (request,) = server.requests
    assert request.headers["X-Team"] == "data"
    assert request.headers["Authorization"] == "Basic abc"
    assert json.loads(request.content) == {
        "provider": routing,
        "model": "m",
        "state": 'é "\n\u2028',
        "questions": {
            "match": {
                "type": "noul",
                "instructions": "Same?",
                "criteria": {"true": "Yes", "false": "No"},
            }
        },
    }


# Settings


@pytest.mark.parametrize("field", ["model", "state", "questions"])
def test_extra_body_cannot_replace_our_fields(field):
    with pytest.raises(ValueError, match=field):
        SystemOneBackend(URL, "m", extra_body={field: "x"})


@pytest.mark.parametrize(
    "url",
    [
        "",
        "localhost:8000",
        "/v1",
        "ftp://host/x",
        "http://",
        "http://host:port/",
        "http://a\nb/",
    ],
)
def test_invalid_urls(url):
    with pytest.raises(ValueError, match="http"):
        SystemOneBackend(url, "m")


@pytest.mark.parametrize(
    "settings",
    [
        {"timeout": 0},
        {"timeout": -1},
        {"timeout": float("nan")},
        {"timeout": float("inf")},
        {"max_attempts": 0},
        {"max_rate_limited": 0},
        {"requests_per_minute": 0},
        {"requests_per_minute": -1},
        {"requests_per_minute": float("nan")},
        {"requests_per_minute": float("inf")},
    ],
)
def test_invalid_settings(settings):
    with pytest.raises(ValueError, match=next(iter(settings))):
        SystemOneBackend(URL, "m", **settings)


@pytest.mark.parametrize("settings", [{"url": URL}, {}])
def test_model_must_not_be_empty(settings):
    with pytest.raises(ValueError, match="model must not be empty"):
        SystemOneBackend(model="", **settings)


@pytest.mark.parametrize("value", [None, "", "  \n"])
def test_missing_key_is_reported_by_variable_name(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("OPENROUTER_API_KEY")
    else:
        monkeypatch.setenv("OPENROUTER_API_KEY", value)
    with pytest.raises(FatalBackendError, match="OPENROUTER_API_KEY is not set"):
        SystemOneBackend()


@pytest.mark.parametrize("value", ["secret\nX-Evil: 1", "secret-é"])
def test_malformed_key_is_rejected_without_showing_it(monkeypatch, value):
    monkeypatch.setenv("OPENROUTER_API_KEY", value)
    with pytest.raises(FatalBackendError, match="OPENROUTER_API_KEY") as caught:
        SystemOneBackend()
    assert "secret" not in str(caught.value)


def test_space_around_a_key_is_ignored(monkeypatch):
    monkeypatch.setenv("LOCAL_KEY", f" {KEY}\n")
    server = Server(ok())
    ask(server, api_key_env="LOCAL_KEY")
    assert server.requests[0].headers["Authorization"] == f"Bearer {KEY}"


# Answers


def test_answer_with_usage():
    usage = {"input_tokens": 190, "output_tokens": 0, "cost": 0.0000038}
    assert ask(Server(ok(0.4, usage=usage))) == Answer(
        0.4, model="m-1", input_tokens=190, output_tokens=0, cost=0.0000038
    )


@pytest.mark.parametrize(
    "usage",
    [
        None,
        [],
        {},
        {"input_tokens": "9", "output_tokens": True, "cost": "1"},
        {"input_tokens": -1, "output_tokens": 1.5, "cost": -1},
    ],
)
def test_missing_or_odd_usage_is_none_not_an_error(usage):
    answer = ask(Server(ok(0.4, usage=usage, model=None)))
    assert answer == Answer(0.4)


def test_refusal_becomes_defer():
    server = Server(
        httpx.Response(200, json={"answers": {"match": {"type": "refusal"}}})
    )
    judge = Judge(SystemOneBackend(URL, "m", transport=server.transport))
    result = asyncio.run(judge.judge({"a": 1}, {"a": 1}))
    assert (result.decision, result.reason) == (Decision.DEFER, Reason.REFUSAL)


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"<html>",
        b"\xff",
        b"[" * 200_000,
        b"null",
        b"[]",
        b"{}",
        b'{"error": {"code": 500}}',
        b'{"answers": null}',
        b'{"answers": {}}',
        b'{"answers": {"other": {"type": "noul", "noul": 0.9}}}',
        b'{"answers": {"match": 0.9}}',
        b'{"answers": {"match": {"noul": 0.9}}}',
        b'{"answers": {"match": {"type": "choice", "noul": 0.9}}}',
        b'{"answers": {"match": {"type": "noul"}}}',
        b'{"answers": {"match": {"type": "noul", "noul": null}}}',
        b'{"answers": {"match": {"type": "noul", "noul": "0.9"}}}',
        b'{"answers": {"match": {"type": "noul", "noul": true}}}',
        b'{"answers": {"match": {"type": "noul", "noul": 1.01}}}',
        b'{"answers": {"match": {"type": "noul", "noul": NaN}}}',
    ],
)
def test_unusable_responses_are_errors_and_not_retried(content):
    server = Server(httpx.Response(200, content=content))
    with pytest.raises(ResponseError):
        ask(server)
    assert len(server.requests) == 1


# Failures and retries

RETRYABLE = [408, 429, 500, 502, 503, 504, 524, 529]


@pytest.mark.parametrize("status", RETRYABLE)
def test_retryable_status_then_success(status, waits):
    server = Server(httpx.Response(status), ok(0.3))
    assert ask(server).probability == 0.3
    assert len(waits) == 1
    assert server.requests[0].content == server.requests[1].content


@pytest.mark.parametrize("status", RETRYABLE)
def test_retryable_status_gives_up(status, waits):
    server = Server(*[httpx.Response(status)] * 3)
    with pytest.raises(BackendError, match=rf"HTTP {status} \(attempts: 3\)") as caught:
        ask(server)
    assert not isinstance(caught.value, FatalBackendError)
    assert (len(server.requests), len(waits)) == (3, 2)


def limited(seconds=None, **headers):
    """A 429, with the time that the limit resets if `seconds` is given."""
    if seconds is not None:
        reset = datetime.now(UTC) + timedelta(seconds=seconds)
        headers["X-RateLimit-Reset"] = str(int(reset.timestamp() * 1000))
    return httpx.Response(429, headers=headers)


def ask_each(server, count, **settings):
    """Ask `count` times with one backend, and return the errors, or None for each."""

    async def run():
        backend = SystemOneBackend(URL, "m", transport=server.transport, **settings)
        errors = []
        for _ in range(count):
            try:
                await backend.ask("PRIVATE", DEFAULT_QUESTION)
                errors.append(None)
            except BackendError as error:
                errors.append(error)
        return errors

    return asyncio.run(run())


def test_reset_soon_is_waited_for(waits):
    assert ask(Server(limited(20), ok(0.3))).probability == 0.3
    assert 19 < waits[0] <= 21


def test_retry_after_comes_before_reset(waits):
    ask(Server(limited(5000, **{"Retry-After": "7"}), ok()))
    assert waits == [7]


def test_reset_far_away_is_not_retried(waits):
    server = Server(limited(5000))
    with pytest.raises(BackendError, match=r"HTTP 429 \(attempts: 1\)") as caught:
        ask(server)
    assert not isinstance(caught.value, FatalBackendError)
    assert waits == []


@pytest.mark.parametrize("value", ["", "soon", "30", "1700000000", "-1", "9" * 40])
def test_unusable_reset_falls_back_to_backoff(value, waits):
    ask(Server(httpx.Response(429, headers={"X-RateLimit-Reset": value}), ok()))
    assert 0.5 <= waits[0] <= 1


def test_ten_rate_limited_pairs_in_a_row_are_fatal():
    errors = ask_each(Server(*[limited(5000)] * 10), 10)
    assert [type(error) for error in errors] == [BackendError] * 9 + [RateLimitError]
    assert isinstance(errors[-1], FatalBackendError)
    reset = datetime.now(UTC) + timedelta(seconds=5000)
    message = str(errors[-1])
    assert "10 pairs in a row were refused (HTTP 429)" in message
    assert re.search(rf"resets at {reset:%Y-%m-%d} \d\d:\d\d:\d\d UTC$", message)


def test_rate_limit_without_a_reset_time_explains_both_kinds():
    errors = ask_each(Server(*[limited()] * 6), 2, max_rate_limited=2)
    assert isinstance(errors[1], RateLimitError)
    assert "didn't say when" in str(errors[1])
    assert "per minute" in str(errors[1]) and "daily" in str(errors[1])


@pytest.mark.parametrize("between", [ok(), httpx.Response(400)])
def test_another_response_starts_the_count_again(between):
    replies = [limited(5000), between, limited(5000), limited(5000)]
    errors = ask_each(Server(*replies), 4, max_rate_limited=2)
    fatal = [isinstance(error, RateLimitError) for error in errors]
    assert fatal == [False, False, False, True]


def test_retries_of_one_pair_count_once():
    errors = ask_each(Server(*[limited()] * 3), 1, max_rate_limited=2)
    assert type(errors[0]) is BackendError


def test_other_failures_never_count_as_rate_limits():
    errors = ask_each(Server(*[httpx.Response(503)] * 9), 3, max_rate_limited=1)
    assert [type(error) for error in errors] == [BackendError] * 3


@pytest.mark.parametrize("status", [201, 204, 302, 307, 400, 409, 413, 422])
def test_other_statuses_are_not_retried(status):
    server = Server(httpx.Response(status, headers={"Location": "http://evil.test/"}))
    with pytest.raises(BackendError, match=f"HTTP {status}") as caught:
        ask(server)
    assert not isinstance(caught.value, FatalBackendError)
    assert len(server.requests) == 1


@pytest.mark.parametrize("status", [401, 402, 403, 404])
def test_fatal_statuses(status):
    server = Server(httpx.Response(status))
    with pytest.raises(FatalBackendError, match=f"HTTP {status}: check"):
        ask(server)
    assert len(server.requests) == 1


@pytest.mark.parametrize(
    "error", [httpx.ConnectError("x"), httpx.ReadError("x"), httpx.ReadTimeout("x")]
)
def test_connection_failures_are_retried(error):
    assert ask(Server(error, error, ok(0.3))).probability == 0.3
    with pytest.raises(BackendError, match=type(error).__name__):
        ask(Server(error, error, error))


def test_max_attempts_of_one_never_retries(waits):
    server = Server(httpx.Response(503))
    with pytest.raises(BackendError):
        ask(server, max_attempts=1)
    assert (len(server.requests), waits) == (1, [])


def test_timeout_covers_the_whole_attempt_and_is_retried():
    attempts = []

    async def handle(request):
        attempts.append(request)
        await asyncio.Event().wait()

    backend = SystemOneBackend(
        URL, "m", timeout=0.01, transport=httpx.MockTransport(handle)
    )
    with pytest.raises(BackendError, match="timed out"):
        asyncio.run(backend.ask("x", DEFAULT_QUESTION))
    assert len(attempts) == 3


def test_cancelling_is_not_treated_as_a_failure():
    attempts = []

    async def handle(request):
        attempts.append(request)
        await asyncio.Event().wait()

    async def run():
        backend = SystemOneBackend(URL, "m", transport=httpx.MockTransport(handle))
        task = asyncio.create_task(backend.ask("x", DEFAULT_QUESTION))
        while not attempts:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert len(attempts) == 1


def test_backoff_doubles_with_jitter_and_is_capped(waits):
    with pytest.raises(BackendError):
        ask(Server(*[httpx.Response(503)] * 10), max_attempts=10)
    full = [1, 2, 4, 8, 16, 32, 60, 60, 60]
    assert len(waits) == len(full)
    for wait, most in zip(waits, full, strict=True):
        assert most / 2 <= wait <= most


@pytest.mark.parametrize(
    ("header", "wait"), [("0", 0), ("7", 7), ("1.5", 1.5), ("60", 60), ("3600", 60)]
)
def test_retry_after_seconds(header, wait, waits):
    ask(Server(httpx.Response(429, headers={"Retry-After": header}), ok()))
    assert waits == [wait]


@pytest.mark.parametrize(
    ("offset", "low", "high"), [(20, 15, 20), (-20, 0, 0), (9999, 60, 60)]
)
@pytest.mark.parametrize("zone", ["GMT", "-0000"])
def test_retry_after_date(offset, low, high, zone, waits):
    date = format_datetime(datetime.now(UTC) + timedelta(seconds=offset), usegmt=True)
    header = {"Retry-After": date.replace("GMT", zone)}
    ask(Server(httpx.Response(503, headers=header), ok()))
    assert low <= waits[0] <= high


@pytest.mark.parametrize("header", ["soon", "", "-5", "nan", "inf"])
def test_unusable_retry_after_falls_back_to_backoff(header, waits):
    ask(Server(httpx.Response(503, headers={"Retry-After": header}), ok()))
    assert 0.5 <= waits[0] <= 1


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(400, text=f"bad: PRIVATE {KEY}"),
        httpx.Response(401, text=f"bad: PRIVATE {KEY}"),
        httpx.Response(503, text=f"bad: PRIVATE {KEY}"),
        httpx.Response(200, text=f"bad: PRIVATE {KEY}"),
        httpx.ConnectError(f"bad: PRIVATE {KEY}"),
    ],
)
def test_errors_never_show_the_key_or_the_records(reply):
    server = Server(reply)
    backend = SystemOneBackend(transport=server.transport, max_attempts=1)
    with pytest.raises((BackendError, ResponseError)) as caught:
        asyncio.run(backend.ask("PRIVATE", DEFAULT_QUESTION))
    shown = "".join(traceback.format_exception(caught.value)) + repr(vars(caught.value))
    assert "PRIVATE" not in shown.replace('ask("PRIVATE"', "")
    assert KEY not in shown + repr(backend)


# Requests per minute


@pytest.fixture
def clock(monkeypatch):
    """A clock that moves only when something waits. Returns request start times."""
    now = [100.0]

    async def sleep(seconds):
        # Real sleepers overlap, so wake at a fixed time instead of adding up.
        wake = now[0] + seconds
        await asyncio.sleep(0)
        now[0] = max(now[0], wake)

    monkeypatch.setattr(system_one, "_sleep", sleep)
    monkeypatch.setattr(system_one, "_now", lambda: now[0])
    return now


def timed_backend(clock, replies, **settings):
    started = []

    def handle(request):
        started.append(clock[0] - 100)
        return replies.pop(0)

    transport = httpx.MockTransport(handle)
    return SystemOneBackend(URL, "m", transport=transport, **settings), started


def test_requests_per_minute_spaces_concurrent_requests(clock):
    backend, started = timed_backend(clock, [ok()] * 5, requests_per_minute=20)

    async def run():
        await asyncio.gather(*[backend.ask("x", DEFAULT_QUESTION) for _ in range(5)])

    asyncio.run(run())
    assert sorted(started) == [0, 3, 6, 9, 12]


def test_requests_per_minute_does_not_wait_when_already_slow(clock):
    backend, started = timed_backend(clock, [ok()] * 3, requests_per_minute=20)

    async def run():
        for _ in range(3):
            await backend.ask("x", DEFAULT_QUESTION)
            clock[0] += 10

    asyncio.run(run())
    assert started == [0, 10, 20]


def test_requests_per_minute_counts_retries(clock):
    busy = httpx.Response(429, headers={"Retry-After": "0"})
    backend, started = timed_backend(clock, [busy, busy, ok()], requests_per_minute=6)
    asyncio.run(backend.ask("x", DEFAULT_QUESTION))
    assert started == [0, 10, 20]


def test_requests_are_not_spaced_by_default(waits):
    server = Server(*[ok()] * 5)
    backend = SystemOneBackend(URL, "m", transport=server.transport)

    async def run():
        await asyncio.gather(*[backend.ask("x", DEFAULT_QUESTION) for _ in range(5)])

    asyncio.run(run())
    assert waits == []


# Lifecycle, and one real request to a server on this machine


def test_leaving_the_judge_closes_the_client():
    async def run():
        async with Judge(SystemOneBackend(URL, "m")) as judge:
            assert not judge.backend._client.is_closed
        return judge.backend._client.is_closed

    assert asyncio.run(run())


def test_real_http_request_to_a_local_server():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.append((self.path, self.headers["Authorization"], body))
            reply = b'{"answers": {"match": {"type": "noul", "noul": 0.01}}}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    async def run(url):
        async with Judge(SystemOneBackend(url, "kev-4b")) as judge:
            return await judge.judge({"name": "Köln"}, {"name": "東京"})

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/v1/systemone"
            result = asyncio.run(run(url))
        finally:
            server.shutdown()
            thread.join()

    assert result.decision is Decision.REJECT
    ((path, key, body),) = received
    assert (path, key) == ("/v1/systemone", None)
    assert json.loads(body)["state"] == (
        'Record A:\nname: "Köln"\n\nRecord B:\nname: "東京"'
    )
