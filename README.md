# jev-cape

A Python library that uses decision models to judge whether two records describe the same entity. For each pair it returns accept, reject or defer.

It is in early development and can't judge pairs yet. See [the specification](docs/spec.md) for the design and milestones.

## Development

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```
