from __future__ import annotations

from collections import Counter

import pytest
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace

from token2token.tokenizer_extension.train_vocab_extension import train_vocab_extension
from token2token.tokenizer_extension.training import (
    TrainingResult,
    train_continued_bpe,
    train_from_token_sequences,
)


def character_bpe() -> Tokenizer:
    tokenizer = Tokenizer(
        BPE(vocab={"[UNK]": 0, "a": 1, "b": 2, "c": 3}, merges=[], unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = Whitespace()
    return tokenizer


def test_training_is_deterministic_for_equal_frequency_pairs():
    first = train_continued_bpe(character_bpe(), ["ac", "ab"], 2)
    second = train_continued_bpe(character_bpe(), ["ac", "ab"], 2)

    assert first.vocab == {"ab": 0, "ac": 1}
    assert first.merges == (("a", "b"), ("a", "c"))
    assert first == second


def test_requested_size_is_capped_when_candidate_heap_is_exhausted():
    result = train_continued_bpe(character_bpe(), ["ab"], 10)

    assert result.requested_size == 10
    assert result.produced_size == 1
    assert result.exhausted is True
    assert result.exhaustion_reason == "empty_pair_queue"


def test_existing_token_collision_is_rejected():
    result = train_from_token_sequences(
        Counter({("a", "b"): 4}),
        base_vocab={"a": 0, "b": 1, "ab": 2},
        extension_size=1,
    )

    assert result.vocab == {}
    assert result.exhaustion_reason == "no_valid_candidates"


def test_duplicate_concatenations_from_distinct_pairs_are_rejected():
    result = train_from_token_sequences(
        Counter({("a", "bc"): 5, ("ab", "c"): 4}),
        base_vocab={"a": 0, "bc": 1, "ab": 2, "c": 3},
        extension_size=2,
    )

    assert result.vocab == {"abc": 0}
    assert result.merges == (("a", "bc"),)
    assert result.exhaustion_reason == "no_valid_candidates"


def test_minimum_frequency_is_enforced():
    result = train_continued_bpe(
        character_bpe(),
        ["ab"],
        extension_size=1,
        min_frequency=2,
    )

    assert result.produced_size == 0
    assert result.exhaustion_reason == "min_frequency"


def test_maximum_token_length_rejects_too_long_candidates():
    result = train_from_token_sequences(
        Counter({("aa", "bb"): 3}),
        base_vocab={"aa": 0, "bb": 1},
        extension_size=1,
        max_token_length=3,
    )

    assert result.produced_size == 0
    assert result.exhaustion_reason == "no_valid_candidates"


def test_distinct_token_sequences_are_not_joined_into_one_word_key():
    frequencies = Counter({("a", "bc"): 3, ("ab", "c"): 2})

    result = train_from_token_sequences(
        frequencies,
        base_vocab={"a": 0, "bc": 1, "ab": 2, "c": 3},
        extension_size=0,
    )

    assert result.word_freqs == frequencies
    assert len(result.word_freqs) == 2


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"extension_size": -1}, "extension_size"),
        ({"extension_size": 1, "min_frequency": 0}, "min_frequency"),
        ({"extension_size": 1, "max_token_length": 0}, "max_token_length"),
    ],
)
def test_invalid_training_limits_fail_clearly(kwargs, message):
    with pytest.raises(ValueError, match=message):
        train_continued_bpe(character_bpe(), ["ab"], **kwargs)


def test_legacy_wrapper_returns_old_fields_and_exhaustion_metadata():
    result = train_vocab_extension(
        character_bpe(),
        ["ab"],
        extension_size=3,
        min_frequency=1,
    )

    assert set(result) >= {
        "vocab",
        "merges",
        "pair_freqs",
        "word_freqs",
        "requested_size",
        "produced_size",
        "exhausted",
        "exhaustion_reason",
    }
    assert result["vocab"] == {"ab": 0}
    assert result["merges"] == [("a", "b")]
    assert result["produced_size"] == 1


def test_result_type_reports_success_without_exhaustion():
    result = train_continued_bpe(character_bpe(), ["ab"], 1)

    assert isinstance(result, TrainingResult)
    assert result.exhausted is False
    assert result.exhaustion_reason == "requested_size_reached"
