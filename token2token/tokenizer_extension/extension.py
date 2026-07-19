from __future__ import annotations

from collections.abc import Mapping, Sequence

from tokenizers import Tokenizer

from token2token.tokenizer_extension.adaptation import recycle_tokens


def extend_tokenizer(
    tokenizer,
    prunned_ids: Sequence[int],
    new_vocab: Mapping[str, int] | Sequence[str],
    new_merges: Sequence[tuple[str, str]] | None = None,
):
    """Compatibility wrapper for safe ID recycling."""
    result = recycle_tokens(
        tokenizer,
        new_vocab,
        recycle_ids=prunned_ids,
        new_merges=new_merges,
    )
    backend = (
        result.tokenizer if isinstance(result.tokenizer, Tokenizer) else result.tokenizer._tokenizer
    )
    return backend, result.new_vocab_map
