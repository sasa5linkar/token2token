"""Compatibility facade for continued-BPE vocabulary training."""

from __future__ import annotations

from collections.abc import Iterable

from token2token.tokenizer_extension.training import (
    _compute_pair_state,
    _merge_pair,
    group_tokens_and_frequencies,
    train_continued_bpe,
)


def fast_group_tokens_and_frequencies(corpus, tokenizer, batch_size=1_000):
    return group_tokens_and_frequencies(
        corpus,
        tokenizer,
        batch_size=batch_size,
        show_progress=True,
    )


def compute_pair_freqs(splits, word_freqs):
    return _compute_pair_state(splits, word_freqs)


def merge_pair(a, b, splits, word_freqs, pair_freqs, queue, where_to_update):
    _merge_pair(
        (a, b),
        splits,
        word_freqs,
        pair_freqs,
        queue,
        where_to_update,
    )
    return splits


def train_vocab_extension(
    tokenizer,
    corpus: Iterable[str],
    extension_size: int,
    max_token_length: int | None = None,
    batch_size: int = 1_000,
    min_frequency: int = 1,
) -> dict:
    """Return the historical dictionary shape plus bounded-training metadata."""
    result = train_continued_bpe(
        tokenizer,
        corpus,
        extension_size,
        max_token_length=max_token_length,
        min_frequency=min_frequency,
        batch_size=batch_size,
        show_progress=True,
    )
    return result.as_legacy_dict()
