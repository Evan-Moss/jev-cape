# jev-cape

Jev **Ca**ndidate **P**air **E**valuation

A Python library that uses decision models to judge whether two records describe the same entity. For each pair it returns accept, reject or defer.

It is in early development. It has only had a brief trial against a real model so far. See [the specification](docs/spec.md) for the design and milestones.

## Command line

Put one pair on each line of a JSONL file. Any other keys, such as an ID, are copied to the output but never sent:

```json
{"id": 1, "left": {"name": "Acme Ltd"}, "right": {"name": "ACME Limited"}}
```

Set `OPENROUTER_API_KEY`, then:

```bash
jev-cape judge pairs.jsonl --requests-per-minute 20 > results.jsonl
```

Each output line has your ID and other keys, plus a `jev_cape` key with the decision or an error. The records themselves are left out; add `--include-records` to keep them. OpenRouter allows 20 requests a minute to free models such as the default. From a copy of this repository, use `uv run jev-cape`.

Run `jev-cape judge --help` for all options. Settings can also go in a TOML file, described in [the specification](docs/spec.md#configuration-file).

## Python

Set `OPENROUTER_API_KEY`, then:

```python
import asyncio

from jev_cape import Judge


async def main():
    async with Judge() as judge:
        result = await judge.judge({"name": "Acme Ltd"}, {"name": "ACME Limited"})
        print(result.decision, result.probability)


asyncio.run(main())
```

This sends both records to OpenRouter and its model provider. The default model is `perplexity/pplx-decider-v1.3:free`, which is free but has a daily request limit. To choose another, use `Judge(SystemOneBackend(model="..."))`.

To judge many pairs, pass any iterable of `Pair`, such as rows from a database query. Pairs are read a few at a time, and results come back in the same order. Inside an async function:

```python
from jev_cape import Judge, Pair, SystemOneBackend

pairs = [Pair({"name": "Acme Ltd"}, {"name": "ACME Limited"}, id=1)]

# OpenRouter allows 20 requests a minute to free models.
backend = SystemOneBackend(requests_per_minute=20)
async with Judge(backend) as judge:
    async for item in judge.judge_many(pairs, concurrency=8):
        if item.error:
            print(item.pair.id, item.error)
        else:
            print(item.pair.id, item.result.decision)
```

The ID is yours to choose and is never sent. A pair that fails doesn't stop the others, but a problem that affects them all, such as a bad API key, raises an error.

To use any other server that accepts the System One format, give its address and model. If it needs a key, name the environment variable that holds it:

```python
from jev_cape import SystemOneBackend

# A server of your own
Judge(SystemOneBackend("http://localhost:8000/v1/systemone", "my-model"))

# TypeSafe
Judge(
    SystemOneBackend(
        "https://api.typesafe.ai/v1/systemone",
        "jev-1.14.0",
        api_key_env="TYPESAFE_API_KEY",
    )
)
```

## Development

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```
