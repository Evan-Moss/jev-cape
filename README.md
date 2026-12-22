# jev-cape

Jev **Ca**ndidate **P**air **E**valuation

A Python library that uses decision models to judge whether two records describe the same entity. For each pair it returns accept, reject or defer.

It is in early development. It has only had a brief trial against a real model so far. See [the specification](docs/spec.md) for the design and milestones.

## Why it works this way

jev-cape follows [Entity Matching using Decision Models](https://arxiv.org/abs/2610.34626) by Aaron Steiner, Ralph Peeters and Christian Bizer (University of Mannheim, 2026). They tested six decision models on 30,225 record pairs from eight benchmarks. Their findings are behind the main design choices:

- **Decision models instead of chat models.** The best one, Perplexity Decider v1.2, had a mean F1 score of 88.1 with no training data. That is 2.7 points below the average of three frontier chat models, at less than 1% of their cost.
- **Defer as well as accept and reject.** The model returns a probability, and the uncertain pairs held 84–99% of the models' mistakes. The four strongest models were sure of 77–89% of pairs and wrong on at most 0.52% of those.
- **Thresholds of 0.95 and 0.05.** This is the rule the authors fixed in advance for passing uncertain pairs to a stronger model. Doing that raised mean F1 by 2.7–4.8 points with a single frontier model. jev-cape only marks the pairs as deferred; what happens to them next is up to you.
- **The `Record A:` / `Record B:` text and the question.** Both are the paper's defaults. No other format it tried raised the four strongest models' mean F1 by more than 0.4 points, and other prompts gained little.

The authors' [code and results](https://github.com/wbsg-uni-mannheim/decision-models-4-entity-matching) are public. This project is independent of them.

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

If a run is interrupted, or some pairs fail because you reached a daily limit, use `--resume` to judge only what is left. It works for the first run too, so you can repeat the same command until everything is done:

```bash
jev-cape judge pairs.jsonl --output results.jsonl --resume
```

If 10 pairs in a row are refused because of a rate limit, the run stops and tells you when the limit resets, if the server says.

Without `--resume`, an existing output file is replaced.

Run `jev-cape judge --help` for all options. Settings can also go in a TOML file, described in [the specification](docs/spec.md#configuration-file).

## Check it on your own data

Before relying on the decisions, try pairs you already know the answers to, both matches and non-matches. Add the answer to each line as `judgement`, which is never sent:

```json
{"id": 1, "judgement": "positive", "left": {"name": "Acme Ltd"}, "right": {"name": "ACME Limited"}}
{"id": 2, "judgement": "negative", "left": {"name": "Acme Ltd"}, "right": {"name": "Acme Foods Ltd"}}
```

```bash
jev-cape judge labelled.jsonl > results.jsonl
jev-cape evaluate results.jsonl
```

This reports false merges, missed matches and how many pairs were deferred, and lists the mistakes. It makes no requests, so you can try other thresholds for free with `--accept-at` and `--reject-at`. Or let it suggest one: `--max-error 0.01` looks for the lowest accept threshold that keeps false merges to 1% of accepted pairs. Showing that takes about 600 accepted pairs.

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
