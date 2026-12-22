"""`jev-cape judge --resume`, run in this process against a scripted backend."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from jev_cape import Answer, BackendError, FatalBackendError
from jev_cape import resume as resume_module
from jev_cape.cli import main

OUT = Path("out.jsonl")


class Scripted:
    """Answers by the pair's number, and records which were asked."""

    asked: list[int] = []
    failing: dict[int, Exception] = {}
    model = "m-1"

    async def ask(self, state, question):
        n = int(state.split("n: ")[1].split("\n")[0])
        self.asked.append(n)
        if n in self.failing:
            raise self.failing[n]
        return Answer(0.99 if n % 2 else None, refused=not n % 2, model=self.model)

    async def aclose(self):
        pass


@pytest.fixture(autouse=True)
def backend(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(Path(__file__).parent)
    monkeypatch.setattr(Scripted, "asked", [])
    monkeypatch.setattr(Scripted, "failing", {})
    monkeypatch.setattr(Scripted, "model", "m-1")
    Path("c.toml").write_text(
        'backend = "x"\n[backends.x]\nclass = "test_resume:Scripted"\n'
    )
    write_input(range(1, 7))
    # The test module can be imported twice, under one name or another.
    sys.modules["test_resume"] = sys.modules[__name__]
    return Scripted


def write_input(numbers, **extra):
    lines = [
        json.dumps({"id": f"p{n}", "left": {"n": n}, "right": {"n": n}} | extra)
        for n in numbers
    ]
    Path("in.jsonl").write_text("\n".join(lines) + "\n")


def judge(*args, resume=True):
    flags = ["--resume"] if resume else []
    return main(
        ["judge", "in.jsonl", "--config=c.toml", "--output=out.jsonl", *flags, *args]
    )


def numbers():
    return [json.loads(x)["jev_cape"]["line"] for x in OUT.read_text().splitlines()]


@pytest.fixture
def whole(backend):
    """The output of an uninterrupted run, which every resumed run should equal."""
    assert judge(resume=False) == 0
    backend.asked.clear()
    return OUT.read_bytes()


def test_without_an_output_file_it_is_a_normal_run(whole, backend, capfd):
    OUT.unlink()
    assert judge() == 0
    assert OUT.read_bytes() == whole
    assert "resuming" not in capfd.readouterr().err


@pytest.mark.parametrize("done", range(7))
def test_only_missing_pairs_are_judged(whole, backend, done, capfd):
    OUT.write_bytes(b"".join(whole.splitlines(keepends=True)[:done]))
    assert judge() == 0
    assert OUT.read_bytes() == whole
    assert sorted(backend.asked) == list(range(done + 1, 7))
    assert f"resuming: {done} pairs already judged" in capfd.readouterr().err


@pytest.mark.parametrize("cut", [1, 20, -2, -1])
def test_a_last_line_cut_short(whole, backend, cut):
    lines = whole.splitlines(keepends=True)
    OUT.write_bytes(b"".join(lines[:3]) + lines[3][:cut])
    assert judge() == 0
    assert OUT.read_bytes() == whole
    # Losing only the line ending loses no result.
    assert sorted(backend.asked) == ([5, 6] if cut == -1 else [4, 5, 6])


def test_failed_pairs_are_retried_and_put_back_in_order(whole, backend):
    backend.failing = {n: BackendError("HTTP 429") for n in (2, 5)}
    OUT.unlink()
    assert judge() == 1
    assert numbers() == [1, 2, 3, 4, 5, 6]
    backend.asked.clear()
    backend.failing = {5: BackendError("HTTP 429")}
    assert judge() == 1
    assert sorted(backend.asked) == [2, 5]
    assert numbers() == [1, 2, 3, 4, 5, 6]
    backend.failing = {}
    assert judge() == 0
    assert OUT.read_bytes() == whole


def test_fatal_error_while_resuming_keeps_results_in_order(whole, backend):
    backend.failing = {n: BackendError("HTTP 429") for n in (2, 5)}
    OUT.unlink()
    judge()
    backend.failing = {5: FatalBackendError("no credit")}
    assert judge("--concurrency=1") == 3
    assert numbers() == [1, 2, 3, 4, 6]
    backend.failing = {}
    assert judge() == 0
    assert OUT.read_bytes() == whole


def test_results_left_out_of_order_by_a_kill(whole, backend):
    lines = whole.splitlines(keepends=True)
    OUT.write_bytes(lines[0] + lines[3] + lines[1])
    assert judge() == 0
    assert sorted(backend.asked) == [3, 5, 6]
    assert OUT.read_bytes() == whole


def test_invalid_input_lines_fail_again_unsent(backend):
    with Path("in.jsonl").open("a") as file:
        file.write('\n{oops\n{"left": {}, "right": {"n": 1}}\n')
    assert judge() == 1
    before = OUT.read_bytes()
    backend.asked.clear()
    assert judge() == 1
    assert backend.asked == []
    assert OUT.read_bytes() == before


def test_pairs_added_to_the_input(whole, backend):
    write_input(range(1, 9))
    assert judge() == 0
    assert sorted(backend.asked) == [7, 8]
    assert numbers() == list(range(1, 9))


def test_nothing_left_to_do(whole, backend):
    assert judge() == 0
    assert backend.asked == []
    assert OUT.read_bytes() == whole


def test_included_records_and_unusual_values(backend):
    record = '{"n": 1, "x": "東京"}'
    Path("in.jsonl").write_text(
        f'\ufeff{{"left": {record}, "right": {record}, "note": "\\ud800", '
        '"jev_cape": "old", "v": 1.0}\n',
        "utf-8",
    )
    assert judge("--include-records") == 0
    before = OUT.read_bytes()
    backend.asked.clear()
    assert judge("--include-records") == 0
    assert backend.asked == []
    assert OUT.read_bytes() == before


def test_a_changed_record_is_noticed_when_records_are_included(backend, capfd):
    assert judge("--include-records") == 0
    text = Path("in.jsonl").read_text().replace('"right": {"n": 3}', '"right": {"n":9}')
    Path("in.jsonl").write_text(text)
    assert judge("--include-records") == 2
    assert "input line 3 doesn't match" in capfd.readouterr().err


def edit(number, change):
    lines = OUT.read_text().splitlines()
    data = json.loads(lines[number - 1])
    change(data)
    lines[number - 1] = json.dumps(data)
    OUT.write_text("\n".join(lines) + "\n")


REFUSED = {
    "ids moved": (lambda: write_input([1, 3, 2, 4, 5, 6]), [], "input line 2 doesn't"),
    "key added": (lambda: write_input(range(1, 7), a=1), [], "input line 1 doesn't"),
    "input shorter": (lambda: write_input([1, 2]), [], "a result for input line 3"),
    "records flag": (lambda: None, ["--include-records"], "--include-records has"),
    "accept_at": (lambda: None, ["--accept-at=0.9"], "different thresholds"),
    "reject_at": (lambda: None, ["--reject-at=0.1"], "different thresholds"),
    "not a result": (lambda: OUT.write_text('{"a": 1}\n'), [], "isn't a result"),
    "odd line": (
        lambda: edit(2, lambda d: d["jev_cape"].update(line=True)),
        [],
        "line 2 isn't a result",
    ),
    "repeated": (
        lambda: edit(2, lambda d: d["jev_cape"].update(line=1)),
        [],
        "line 2 repeats the result for input line 1",
    ),
    "bad JSON": (lambda: OUT.write_text("PRIVATE\n"), [], "line 1: invalid JSON"),
}


@pytest.mark.parametrize("case", REFUSED)
def test_a_file_from_another_run_is_refused_and_unchanged(whole, backend, case, capfd):
    change, args, message = REFUSED[case]
    change()
    before = OUT.read_bytes()
    assert judge(*args) == 2
    err = capfd.readouterr().err
    assert message in err
    assert "PRIVATE" not in err
    assert OUT.read_bytes() == before
    assert backend.asked == []


def test_input_line_that_is_no_longer_a_pair(whole, backend, capfd):
    lines = Path("in.jsonl").read_text().splitlines()
    lines[1] = '{"id": "p2"}'
    Path("in.jsonl").write_text("\n".join(lines))
    assert judge() == 2
    assert "input line 2 doesn't match" in capfd.readouterr().err


def test_a_changed_model_gives_one_warning(whole, backend, capfd):
    OUT.write_bytes(b"".join(whole.splitlines(keepends=True)[:2]))
    backend.model = "m-2"
    assert judge() == 0
    err = capfd.readouterr().err
    assert err.count("warning: m-2 is answering, but earlier results are from m-1") == 1
    assert numbers() == [1, 2, 3, 4, 5, 6]


def test_the_same_model_gives_no_warning(whole, capfd):
    OUT.write_bytes(b"".join(whole.splitlines(keepends=True)[:2]))
    assert judge() == 0
    assert "warning" not in capfd.readouterr().err


def test_needs_an_output_file(capfd):
    assert main(["judge", "in.jsonl", "--config=c.toml", "--resume"]) == 2
    assert "--resume needs --output" in capfd.readouterr().err


def test_output_must_be_a_regular_file(capfd):
    assert judge("--output=/dev/null") == 2
    assert "not a regular file" in capfd.readouterr().err


def test_output_cannot_be_the_input(capfd):
    before = Path("in.jsonl").read_bytes()
    assert judge("--output=in.jsonl") == 2
    assert "input file" in capfd.readouterr().err
    assert Path("in.jsonl").read_bytes() == before


def test_input_cannot_be_a_pipe(whole):
    code = "import sys; from jev_cape.cli import main; sys.exit(main(sys.argv[1:]))"
    command = [sys.executable, "-c", code, "judge", "-", "--output=out.jsonl"]
    done = subprocess.run(
        [*command, "--resume", "--url=http://127.0.0.1:9", "--model=m"],
        input=Path("in.jsonl").read_bytes(),
        capture_output=True,
    )
    assert done.returncode == 2
    assert b"needs an input file, not a pipe" in done.stderr
    assert OUT.read_bytes() == whole


def test_link_and_permissions_survive_a_rewrite(whole):
    real = Path("real.jsonl")
    lines = whole.splitlines(keepends=True)
    real.write_bytes(lines[2] + lines[0])
    real.chmod(0o640)
    OUT.unlink()
    OUT.symlink_to(real)
    assert judge() == 0
    assert OUT.is_symlink()
    assert real.read_bytes() == whole
    assert real.stat().st_mode & 0o777 == 0o640


def test_a_failed_rewrite_loses_nothing(whole, monkeypatch, capfd):
    before = whole + b'{"cut'
    OUT.write_bytes(before)

    def full(*args):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(resume_module.os, "fsync", full)
    assert judge() == 2
    assert "can't resume out.jsonl: No space left" in capfd.readouterr().err
    assert OUT.read_bytes() == before
    assert not list(Path().glob("*.tmp"))


def test_killed_run_can_be_resumed(whole, backend):
    """A real process, killed without warning part of the way through."""
    write_input(range(1, 201))
    OUT.unlink()
    Path("slow.py").write_text(
        "import asyncio\nfrom jev_cape import Answer\n"
        "class Slow:\n"
        "    async def ask(self, state, question):\n"
        "        await asyncio.sleep(0.05)\n"
        "        return Answer(0.99, model='m-1')\n"
        "    async def aclose(self): pass\n"
    )
    Path("slow.toml").write_text('backend="x"\n[backends.x]\nclass="slow:Slow"\n')
    script = Path(sys.executable).with_name("jev-cape")
    process = subprocess.Popen(
        [script, "judge", "in.jsonl", "--config=slow.toml", "--output=out.jsonl"],
        env=os.environ | {"PYTHONPATH": "."},
    )
    deadline = time.monotonic() + 10
    while not (OUT.exists() and OUT.stat().st_size) and time.monotonic() < deadline:
        time.sleep(0.01)
    process.send_signal(signal.SIGKILL)
    process.wait()
    kept = OUT.read_bytes().count(b"\n")
    assert 0 < kept < 200
    assert judge() == 0
    assert sorted(backend.asked) == list(range(kept + 1, 201))
    assert numbers() == list(range(1, 201))
