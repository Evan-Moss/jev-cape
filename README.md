# jev-cape

Jev **Ca**ndidate **P**air **E**valuation

A Python library that uses decision models to judge whether two records describe the same entity. For each pair it returns accept, reject or defer.

It is in early development. It can judge single pairs from Python, but batches and the command line are still to come. The connection to OpenRouter has only been tested against mocked servers so far. See [the specification](docs/spec.md) for the design and milestones.

## Use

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

This sends both records to OpenRouter and its model provider. The default model is `perplexity/pplx-decider-v1.3:free`, which is free but has a daily request limit. To choose another, use `Judge(SystemOneBackend.openrouter(model="..."))`.

To use a server of your own instead, pass a backend:

```python
from jev_cape import SystemOneBackend

Judge(SystemOneBackend("http://localhost:8000/v1/systemone", "my-model"))
```

## Development

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```
