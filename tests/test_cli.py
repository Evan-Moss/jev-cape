"""The command, run in this process against a fake backend or a local server."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from jev_cape import Answer, FatalBackendError, __version__
from jev_cape.cli import main

SCRIPT = Path(sys.executable).with_name("jev-cape")
KEY = "sk-very-secret"


class HalfBackend:
    """A custom backend class without `aclose`."""

    async def ask(self, state, question):
        raise NotImplementedError


class DyingBackend:
    """Answers `good` pairs, then runs out of credit."""

    def __init__(self, good):
        self.good = good

    async def ask(self, state, question):
        if self.good == 0:
            raise FatalBackendError("no credit")
        self.good -= 1
        return Answer(0.99)

    async def aclose(self):
        pass


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(Path(__file__).parent)
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    return tmp_path


@pytest.fixture
def server():
    """A local System One server. `replies` are (status, probability), then repeat."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.requests.append((self.headers["Authorization"], body))
            if state.hang:
                state.release.wait(10)
            status = state.status
            if state.limit is not None and len(state.requests) > state.limit:
                status = 429
            answer = {"type": "noul", "noul": state.probability}
            usage = {"input_tokens": 100, "output_tokens": 0, "cost": 0.25}
            data = {"model": "m-1", "answers": {"match": answer}, "usage": usage}
            reply = json.dumps(data).encode()
            try:
                self.send_response(status)
                if status == 429:
                    self.send_header("X-RateLimit-Reset", "4102444800000")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)
            except ConnectionError:
                pass

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as state:
        state.requests, state.status, state.probability = [], 200, 0.99
        state.limit = None  # Requests answered before every other gets a 429.
        state.hang, state.release = False, threading.Event()
        state.url = f"http://127.0.0.1:{state.server_port}/v1/systemone"
        thread = threading.Thread(target=state.serve_forever, args=(0.01,))
        thread.start()
        yield state
        state.release.set()
        state.shutdown()
        thread.join()


def write_pairs(count=1, name="pairs.jsonl"):
    lines = [json.dumps({"left": {"n": n}, "right": {"n": n}}) for n in range(count)]
    Path(name).write_text("\n".join(lines))
    return name


def fake(replies, extra=""):
    """Write a config file that uses a fake backend."""
    Path("fake.toml").write_text(
        f"""
backend = "fake"
{extra}
[backends.fake]
class = "jev_cape.testing:FakeBackend"
options = {{ replies = {json.dumps(replies)} }}
"""
    )
    return "--config=fake.toml"


def run(capfdbinary, *args):
    status = main(["judge", *args])
    out, err = capfdbinary.readouterr()
    return status, [json.loads(line) for line in out.splitlines()], err.decode()


# Output


@pytest.mark.parametrize("include", [False, True])
def test_every_kind_of_line(capfdbinary, include):
    Path("pairs.jsonl").write_bytes(
        b'{"left": {"n": 1}, "right": {"n": 1}, "judgement": "positive"}\n'
        b"\n"
        b'{"left": {"n": "\xc3\xa9"}, "right": {"n": 2}, "jev_cape": "old"}\n'
        b"{oops\n"
        b'{"left": {}, "right": {"n": 1}, "id": 7}\n'
        b'{"left": {"n": 3}, "right": {"n": 3}}'
    )
    flags = ["--include-records"] if include else []
    replies = fake([0.99, 0.01, 0.5])
    status, lines, err = run(capfdbinary, "pairs.jsonl", replies, *flags)
    assert status == 1
    common = {
        "reason": "threshold",
        "accept_at": 0.95,
        "reject_at": 0.05,
        "model": None,
        "input_tokens": None,
        "output_tokens": None,
        "cost": None,
    }
    expected = [
        {
            "left": {"n": 1},
            "right": {"n": 1},
            "judgement": "positive",
            "jev_cape": {"line": 1, "decision": "accept", "probability": 0.99} | common,
        },
        {
            "left": {"n": "é"},
            "right": {"n": 2},
            "jev_cape": {"line": 3, "decision": "reject", "probability": 0.01} | common,
        },
        {"jev_cape": lines[2]["jev_cape"]},
        {
            "left": {},
            "right": {"n": 1},
            "id": 7,
            "jev_cape": {
                "line": 5,
                "error": {"type": "InputError", "message": "'left' is empty"},
            },
        },
        {
            "left": {"n": 3},
            "right": {"n": 3},
            "jev_cape": {"line": 6, "decision": "defer", "probability": 0.5} | common,
        },
    ]
    if not include:
        for line in expected:
            line.pop("left", None)
            line.pop("right", None)
    assert lines == expected
    assert lines[2]["jev_cape"]["line"] == 4
    assert lines[2]["jev_cape"]["error"]["type"] == "InputError"
    assert err == "jev-cape: 1 accept, 1 reject, 1 defer, 2 failed\n"


def test_success_reports_details_and_cost(capfdbinary, server):
    status, lines, err = run(
        capfdbinary, write_pairs(3), "--url", server.url, "--model", "my-model"
    )
    assert status == 0
    assert [line["jev_cape"]["line"] for line in lines] == [1, 2, 3]
    assert lines[0]["jev_cape"] == {
        "line": 1,
        "decision": "accept",
        "probability": 0.99,
        "reason": "threshold",
        "accept_at": 0.95,
        "reject_at": 0.05,
        "model": "m-1",
        "input_tokens": 100,
        "output_tokens": 0,
        "cost": 0.25,
    }
    assert "3 accept, 0 reject, 0 defer, 0 failed, reported cost 0.750000" in err
    assert {body["model"] for _, body in server.requests} == {"my-model"}


def test_records_are_left_out_unless_asked_for(capfdbinary):
    Path("p.jsonl").write_text(
        '{"id": 1, "left": {"n": "PRIVATE"}, "right": {"n": "PRIVATE"}}\n'
        '{"id": 2, "left": {"n": "PRIVATE"}, "right": "PRIVATE"}\n'
        '{"id": 3, "left": {"n": "PRIVATE"}}\n'
        '{"id": 4, "left": {"n": "PRIVATE"'
    )
    main(["judge", "p.jsonl", fake(0.99)])
    out, err = capfdbinary.readouterr()
    assert b"PRIVATE" not in out + err
    lines = [json.loads(line) for line in out.splitlines()]
    assert [line.get("id") for line in lines] == [1, 2, 3, None]
    assert [line["jev_cape"]["line"] for line in lines] == [1, 2, 3, 4]


def test_other_keys_are_never_sent(capfdbinary, server):
    Path("p.jsonl").write_text('{"left":{"n":1},"right":{"n":1},"secret":"PRIVATE"}')
    run(capfdbinary, "p.jsonl", "--url", server.url, "--model", "m")
    ((_, body),) = server.requests
    assert "PRIVATE" not in json.dumps(body)


def test_non_ascii_is_readable_and_broken_unicode_still_gives_json(capfdbinary):
    Path("p.jsonl").write_text(
        '{"left": {"n": "東京"}, "right": {"n": 1}}\n'
        '{"left": {"n": 1}, "right": {"n": 1}, "note": "\\ud800"}\n',
        "utf-8",
    )
    assert main(["judge", "p.jsonl", fake(0.5), "--include-records"]) == 0
    first, second = capfdbinary.readouterr().out.splitlines()
    assert "東京" in first.decode()
    assert json.loads(second)["note"] == "\ud800"


def test_empty_input(capfdbinary):
    Path("p.jsonl").write_text("\n\n")
    assert run(capfdbinary, "p.jsonl", fake([]))[:2] == (0, [])


def test_output_file(capfdbinary):
    Path("out.jsonl").write_text("old contents\n" * 100)
    status, lines, _ = run(
        capfdbinary, write_pairs(2), fake(0.99), "--output", "out.jsonl"
    )
    assert (status, lines) == (0, [])
    written = Path("out.jsonl").read_text().splitlines()
    assert [json.loads(line)["jev_cape"]["line"] for line in written] == [1, 2]


@pytest.mark.parametrize("link", [False, True])
def test_output_cannot_overwrite_the_input(capfdbinary, link):
    write_pairs()
    before = Path("pairs.jsonl").read_text()
    target = "pairs.jsonl"
    if link:
        target = "link.jsonl"
        os.link("pairs.jsonl", target)
    status, _, err = run(capfdbinary, "pairs.jsonl", fake(0.99), "--output", target)
    assert status == 2
    assert "input file" in err
    assert Path("pairs.jsonl").read_text() == before


def test_bad_settings_do_not_empty_the_output_file(capfdbinary):
    Path("out.jsonl").write_text("keep me")
    status, _, _ = run(
        capfdbinary, write_pairs(), "--output", "out.jsonl", "--accept-at", "2"
    )
    assert status == 2
    assert Path("out.jsonl").read_text() == "keep me"


# Exit codes


@pytest.mark.parametrize("status", [401, 402])
def test_fatal_error_stops_the_run(capfdbinary, server, status):
    server.status = status
    code, lines, err = run(
        capfdbinary, write_pairs(50), "--url", server.url, "--model", "m"
    )
    assert (code, lines) == (3, [])
    assert f"stopped: the server returned HTTP {status}" in err
    assert len(server.requests) <= 8


def test_results_before_a_fatal_error_are_kept(capfdbinary):
    Path("c.toml").write_text(
        'backend = "x"\n[backends.x]\nclass = "test_cli:DyingBackend"\n'
        "options = { good = 2 }"
    )
    code, lines, err = run(
        capfdbinary, write_pairs(5), "--config=c.toml", "--concurrency=1"
    )
    assert code == 3
    assert [line["jev_cape"]["line"] for line in lines] == [1, 2]
    assert "stopped: no credit" in err
    assert "2 accept" in err


def test_failed_requests_are_reported_per_line(capfdbinary, server):
    server.status = 400
    code, lines, err = run(
        capfdbinary, write_pairs(2), "--url", server.url, "--model", "m"
    )
    assert code == 1
    assert lines[1]["jev_cape"] == {
        "line": 2,
        "error": {"type": "BackendError", "message": "the server returned HTTP 400"},
    }
    assert "2 failed" in err


def test_rate_limit_stops_the_run_and_resume_finishes_it(capfdbinary, server):
    args = [write_pairs(100), "--url", server.url, "--model", "m", "--output=o.jsonl"]
    server.limit = 30
    code, _, err = run(capfdbinary, *args)
    assert code == 3
    assert "stopped: rate limit reached: 10 pairs in a row were refused" in err
    assert "resets at 2100-01-01 00:00:00 UTC" in err
    assert "30 accept" in err
    assert "run the same command again with --resume added to judge the rest" in err
    # Those in progress when it stopped, but not the rest of the file.
    assert len(server.requests) < 60
    code, _, err = run(capfdbinary, *args, "--resume")
    assert code == 3
    assert "run the same command again to judge the rest" in err
    server.limit = None
    server.requests.clear()
    code, _, err = run(capfdbinary, *args, "--resume")
    assert code == 0
    assert len(server.requests) == 70
    lines = [json.loads(line) for line in Path("o.jsonl").read_text().splitlines()]
    assert [line["jev_cape"]["line"] for line in lines] == list(range(1, 101))
    assert all(line["jev_cape"]["decision"] == "accept" for line in lines)


def test_rate_limit_advice_for_standard_output(capfdbinary, server):
    Path("c.toml").write_text(
        f'backend = "x"\n[backends.x]\nurl = "{server.url}"\nmodel = "m"\n'
        "max_rate_limited = 3\n"
    )
    server.limit = 0
    code, _, err = run(capfdbinary, write_pairs(50), "--config=c.toml")
    assert code == 3
    assert "3 pairs in a row" in err
    assert "use --output FILE --resume instead of standard output" in err


def test_write_errors_stop_the_run(capfdbinary):
    if not os.path.exists("/dev/full"):
        pytest.skip("needs /dev/full")
    code, _, err = run(capfdbinary, write_pairs(), fake(0.99), "--output", "/dev/full")
    assert code == 3
    assert "stopped:" in err


def test_missing_input_and_unwritable_output(capfdbinary):
    code, _, err = run(capfdbinary, "nope.jsonl", fake(0.5))
    assert code == 2
    assert "can't read nope.jsonl: No such file" in err
    code, _, err = run(capfdbinary, write_pairs(), fake(0.5), "--output", "no/dir/x")
    assert code == 2
    assert "can't write no/dir/x: No such file" in err


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["judge"],
        ["other"],
        ["judge", "x", "--nope"],
        ["judge", "x", "--accept-at", "high"],
        ["judge", "x", "--serialiser", "xml"],
    ],
)
def test_bad_arguments(args, capsys):
    with pytest.raises(SystemExit) as caught:
        main(args)
    assert caught.value.code == 2
    assert "usage:" in capsys.readouterr().err


# The installed command, in its own process


def start(*args, **settings):
    return subprocess.Popen(
        [SCRIPT, "judge", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **settings,
    )


def test_installed_command_with_standard_streams():
    line = '{"left": {"n": 1}, "right": {"n": 1}}\n'
    done = subprocess.run(
        [SCRIPT, "judge", "-", fake(0.99)],
        input=line * 2,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert done.returncode == 0
    assert len(done.stdout.splitlines()) == 2
    assert done.stderr == "jev-cape: 2 accept, 0 reject, 0 defer, 0 failed\n"


def test_version_and_help():
    for flag, text in (("--version", __version__), ("--help", "judge")):
        done = subprocess.run([SCRIPT, flag], capture_output=True, text=True)
        assert done.returncode == 0
        assert text in done.stdout


def test_closed_pipe_stops_quietly():
    process = start(write_pairs(20_000), fake(0.99))
    process.stdout.readline()
    process.stdout.close()
    assert process.wait(30) == 3
    assert process.stderr.read() == b""
    process.stderr.close()


def test_ctrl_c_stops_and_reports(server):
    server.hang = True
    process = start(write_pairs(5), "--url", server.url, "--model", "m")
    deadline = time.monotonic() + 20
    while not server.requests and time.monotonic() < deadline:
        time.sleep(0.01)
    process.send_signal(signal.SIGINT)
    out, err = process.communicate(timeout=30)
    assert process.returncode == 130
    assert out == b""
    assert err == (
        b"jev-cape: interrupted\njev-cape: 0 accept, 0 reject, 0 defer, 0 failed\n"
    )


# Settings


def test_flags_override_the_file_and_the_file_overrides_defaults(capfdbinary):
    config = fake(0.7, "thresholds = { accept_at = 0.6, reject_at = 0.2 }")
    pairs = write_pairs()

    def limits(*args):
        _, ((line),), _ = run(capfdbinary, pairs, config, *args)
        result = line["jev_cape"]
        return result["decision"], result["accept_at"], result["reject_at"]

    assert limits() == ("accept", 0.6, 0.2)
    assert limits("--accept-at", "0.8") == ("defer", 0.8, 0.2)
    assert limits("--accept-at=0.9", "--reject-at=0.75") == ("reject", 0.9, 0.75)


def test_zero_is_a_real_setting_not_a_missing_one(capfdbinary):
    config = fake(0.03, "thresholds = { reject_at = 0.04 }")
    _, (line,), _ = run(capfdbinary, write_pairs(), config, "--reject-at", "0")
    assert line["jev_cape"]["decision"] == "defer"


def test_named_backends(capfdbinary, server, monkeypatch):
    monkeypatch.setenv("LOCAL_KEY", "local-key")
    Path("c.toml").write_text(
        f"""
backend = "one"
serialiser = "json_object"
concurrency = 2

[backends.one]
url = "{server.url}"
model = "model-one"
api_key_env = "LOCAL_KEY"
headers = {{ X-Team = "data" }}
extra_body = {{ user = "me" }}
timeout = 5
max_attempts = 1
requests_per_minute = 60000

[backends.two]
url = "{server.url}"
model = "model-two"
"""
    )
    pairs = write_pairs()
    for args in (
        [],
        ["--backend=two"],
        ["--model=other"],
        ["--serialiser=record_lines"],
    ):
        assert run(capfdbinary, pairs, "--config=c.toml", *args)[0] == 0
    one, two, other, lines = server.requests
    assert (one[0], one[1]["model"], one[1]["user"]) == (
        "Bearer local-key",
        "model-one",
        "me",
    )
    assert one[1]["state"].startswith('{"record_a"')
    assert (two[0], two[1]["model"]) == (None, "model-two")
    assert (other[0], other[1]["model"]) == ("Bearer local-key", "other")
    assert lines[1]["state"].startswith("Record A:")


def test_url_flag_never_uses_a_key_from_elsewhere(capfdbinary, server, monkeypatch):
    monkeypatch.setenv("FILE_KEY", "file-key")
    Path("c.toml").write_text(
        'backend = "x"\n[backends.x]\nurl = "https://x.test/"\nmodel = "m"\n'
        'api_key_env = "FILE_KEY"'
    )
    args = [write_pairs(), "--config=c.toml", "--url", server.url]
    assert run(capfdbinary, *args, "--model=m")[0] == 0
    assert run(capfdbinary, *args, "--model=m", "--api-key-env=FILE_KEY")[0] == 0
    assert [key for key, _ in server.requests] == [None, "Bearer file-key"]
    code, _, err = run(capfdbinary, *args)
    assert code == 2
    assert "model is required" in err


def test_requests_per_minute_flag(capfdbinary, server):
    started = time.monotonic()
    args = ["--url", server.url, "--model=m", "--requests-per-minute=600"]
    assert run(capfdbinary, write_pairs(4), *args)[0] == 0
    assert time.monotonic() - started >= 0.29


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ("backend = ", "isn't valid TOML"),
        ("colour = 1", "unknown setting 'colour'"),
        ("concurrency = 0", "at least 1"),
        ("concurrency = true", "must be a whole number"),
        ("concurrency = 1.5", "must be a whole number"),
        ("backend = 5", "must be text"),
        ('serialiser = "xml"', "unknown serialiser 'xml'"),
        ("thresholds = 5", "must be a table"),
        ("[thresholds]\naccept = 0.9", "[thresholds]: unknown setting 'accept'"),
        ('[thresholds]\naccept_at = "0.9"', "must be a number"),
        ("[thresholds]\naccept_at = nan", "reject_at <= accept_at"),
        ("[thresholds]\naccept_at = 0.01", "reject_at <= accept_at"),
        ('backend = "x"', "no backend 'x' in the config file (it has: none)"),
        ('backend = "x"\n[backends.a]\n[backends.b]', "(it has: a, b)"),
        ("[backends]\nx = 5", "[backends.x] must be a table"),
        ("[backends.x]\nmodle = 'm'", "[backends.x]: unknown setting 'modle'"),
        ("[backends.x]\napi_key = 'k'", "unknown setting 'api_key'"),
        ("[backends.x]\nheaders = { a = 1 }", "header a must be text"),
        ("[backends.x]\nclass = 'a:B'\nurl = 'u'", "unknown setting 'url'"),
        ("backend = 'x'\n[backends.x]\nurl = 'nope'\nmodel = 'm'", "http"),
        ("backend = 'x'\n[backends.x]\nurl = 'http://x.test'", "model is required"),
        ("backend = 'x'\n[backends.x]\napi_key_env = 'NOPE'", "NOPE is not set"),
        ("backend = 'x'\n[backends.x]\ntimeout = 0", "timeout"),
        ("backend = 'x'\n[backends.x]\nclass = 'nocolon'", "must look like"),
        ("backend = 'x'\n[backends.x]\nclass = 'no_such_mod:B'", "No module named"),
        ("backend = 'x'\n[backends.x]\nclass = 'json:Nope'", "can't load class"),
        ("backend = 'x'\n[backends.x]\nclass = 'fractions:Fraction'", "no ask method"),
        ("backend = 'x'\n[backends.x]\nclass = 'test_cli:HalfBackend'", "no aclose"),
        (
            "backend = 'x'\n[backends.x]\nclass = 'test_cli:HalfBackend'\n"
            "options = { a = 1 }",
            "can't create 'test_cli:HalfBackend': TypeError",
        ),
    ],
)
def test_bad_config_files(capfdbinary, config, message):
    Path("c.toml").write_text(config)
    code, lines, err = run(capfdbinary, write_pairs(), "--config=c.toml")
    assert (code, lines) == (2, [])
    assert message in err


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--config=nope.toml"], "can't read nope.toml: No such file"),
        (["--backend=x"], "no backend 'x'"),
        (["--backend=x", "--url=http://x.test"], "use --url or --backend"),
        (["--url=http://x.test"], "model is required"),
        (["--concurrency=0"], "at least 1"),
        (["--accept-at=nan"], "reject_at <= accept_at"),
        (["--requests-per-minute=0"], "requests_per_minute"),
        (["--api-key-env=NOPE"], "NOPE is not set"),
    ],
)
def test_bad_flags(capfdbinary, args, message):
    code, lines, err = run(capfdbinary, write_pairs(), *args)
    assert (code, lines) == (2, [])
    assert message in err


@pytest.mark.parametrize(
    "flag", ["--model=m", "--api-key-env=X", "--requests-per-minute=5"]
)
def test_server_flags_cannot_change_a_custom_class(capfdbinary, flag):
    code, _, err = run(capfdbinary, write_pairs(), fake(0.5), flag)
    assert code == 2
    assert flag.split("=")[0] + " can't be used with 'fake'" in err


def test_the_default_config_name_is_not_read_automatically(capfdbinary, server):
    Path("jev-cape.toml").write_text("this is not TOML")
    args = ["--url", server.url, "--model=m"]
    assert run(capfdbinary, write_pairs(), *args)[0] == 0


def test_config_file_that_is_not_utf_8(capfdbinary):
    Path("c.toml").write_bytes(b"\xff")
    code, _, err = run(capfdbinary, write_pairs(), "--config=c.toml")
    assert code == 2
    assert "isn't valid TOML" in err
