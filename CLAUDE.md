# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

jev-cape is a Python library that uses decision models to judge whether two records are the same entity. `docs/spec.md` holds the design and the milestones; follow it, and update it when a decision changes. Milestones 1 to 8 are done.

- Code is in `src/jev_cape/` and tests are in `tests/`.
- The core must not import nomenklatura.
- Tests must run offline. The live test in `tests/test_live.py` is opt-in.

## Working agreement

- Commit every finished milestone with a good commit message. It needs extensive tests, and all tests must pass.
- Push only when the user asks.

## Next steps

1. Convert the user's existing labelled pairs to JSONL with a `judgement` key, then run `jev-cape judge` and `jev-cape evaluate` on them. Still to ask the user: how many pairs there are, their format, and whether they include known non-matches. False merges matter much more to the user than missed matches; the working limit is 1 in 100 accepted pairs.
2. The "Later" list in `docs/spec.md`: resuming an interrupted run, then the nomenklatura adapter.

## Commands

- Install: `uv sync`
- All tests: `uv run pytest`
- One test: `uv run pytest tests/test_package.py::test_version_matches_package_metadata`
- Live test: `uv run pytest -m live`. It needs `OPENROUTER_API_KEY` and uses the account's request limit, so run it only when the user asks.
- Lint: `uv run ruff check`
- Format: `uv run ruff format` (add `--check` to only check)

`.github/workflows/tests.yml` runs the tests, lint and format checks on Python 3.11 and 3.14 for each push to `main` and each pull request.

`.python-version` selects Python 3.11, the oldest supported version. uv downloads it if needed.

## Dev container

- `.devcontainer/devcontainer.json` uses the prebuilt image `mcr.microsoft.com/devcontainers/base:resolute` (Ubuntu), with Node.js, the Claude Code CLI and uv installed as dev container features. There is no Dockerfile and no `postCreateCommand`.
- Changes to `devcontainer.json` take effect only after the container is rebuilt. Tools installed by hand inside the running container are lost on rebuild, so add lasting ones as features or through `postCreateCommand`.
- `.devcontainer/devcontainer-lock.json` pins each feature to a version and digest. Keep it in step with the features listed in `devcontainer.json`.
- `.github/dependabot.yml` checks weekly for updates to dev container features, Python packages and GitHub Actions.
