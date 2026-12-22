"""Calls OpenRouter for real. Run with `uv run pytest -m live`.

Needs OPENROUTER_API_KEY and uses a few requests of the free daily limit.
"""

import asyncio

import pytest

from jev_cape import Judge


@pytest.mark.live
def test_default_backend_answers():
    async def run():
        async with Judge() as judge:
            same = await judge.judge(
                {"title": "Dune", "author": "Frank Herbert", "isbn": "9780441013593"},
                {"title": "DUNE", "author": "Herbert, F.", "isbn": "9780441013593"},
            )
            different = await judge.judge(
                {"title": "Dune", "author": "Frank Herbert", "isbn": "9780441013593"},
                {"title": "Emma", "author": "Jane Austen", "isbn": "9780141439587"},
            )
            return same, different

    same, different = asyncio.run(run())
    assert same.probability > 0.5 > different.probability
    assert same.model
    assert same.input_tokens > 0
