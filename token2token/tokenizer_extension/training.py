from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import islice
from typing import Any

from tqdm import tqdm

TokenSequence = tuple[str, ...]
TokenPair = tuple[str, str]


@dataclass(frozen=True)
class TrainingResult:
    """Result of bounded continued-BPE merge training."""

    vocab: dict[str, int]
    merges: tuple[TokenPair, ...]
    pair_freqs: dict[TokenPair, int]
    word_freqs: Counter[TokenSequence]
    requested_size: int
    produced_size: int
    exhausted: bool
    exhaustion_reason: str

    def as_legacy_dict(self) -> dict[str, Any]:
        return {
            "vocab": dict(self.vocab),
            "merges": list(self.merges),
            "pair_freqs": dict(self.pair_freqs),
            "word_freqs": dict(self.word_freqs),
            "requested_size": self.requested_size,
            "produced_size": self.produced_size,
            "exhausted": self.exhausted,
            "exhaustion_reason": self.exhaustion_reason,
        }


def _encoding_values(encoding, attribute: str) -> list:
    values = getattr(encoding, attribute)
    return list(values() if callable(values) else values)


def group_tokens_and_frequencies(
    corpus: Iterable[str],
    tokenizer,
    *,
    batch_size: int = 1_000,
    show_progress: bool = False,
) -> Counter[TokenSequence]:
    """Group backend-tokenized pieces by word without joining their identities."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    backend = getattr(tokenizer, "_tokenizer", tokenizer)
    encode_batch = getattr(backend, "encode_batch", None)
    if not callable(encode_batch):
        raise TypeError("tokenizer must provide an encode_batch backend")

    frequencies: Counter[TokenSequence] = Counter()
    corpus_iter = iter(corpus)
    progress = tqdm(desc="Tokenizing corpus", unit="docs", disable=not show_progress)
    try:
        while True:
            batch = list(islice(corpus_iter, batch_size))
            if not batch:
                break
            if not all(isinstance(text, str) for text in batch):
                raise TypeError("corpus must yield strings")
            try:
                encodings = encode_batch(batch, add_special_tokens=False)
            except TypeError:
                encodings = encode_batch(batch)

            grouped_words = []
            for encoding in encodings:
                tokens = _encoding_values(encoding, "tokens")
                word_ids = _encoding_values(encoding, "word_ids")
                if len(tokens) != len(word_ids):
                    raise ValueError("tokenizer returned mismatched tokens and word IDs")

                current_word_id = None
                current_tokens: list[str] = []
                found_word_id = False
                for token, word_id in zip(tokens, word_ids, strict=True):
                    if word_id is None:
                        continue
                    found_word_id = True
                    if current_tokens and word_id != current_word_id:
                        grouped_words.append(tuple(current_tokens))
                        current_tokens = []
                    current_word_id = word_id
                    current_tokens.append(token)
                if current_tokens:
                    grouped_words.append(tuple(current_tokens))
                elif tokens and not found_word_id:
                    grouped_words.append(tuple(tokens))

            frequencies.update(grouped_words)
            progress.update(len(batch))
    finally:
        progress.close()
    return frequencies


def _compute_pair_state(
    splits: Mapping[TokenSequence, TokenSequence],
    word_freqs: Mapping[TokenSequence, int],
) -> tuple[dict[TokenPair, int], dict[TokenPair, set[TokenSequence]]]:
    pair_freqs: dict[TokenPair, int] = defaultdict(int)
    where_to_update: dict[TokenPair, set[TokenSequence]] = defaultdict(set)
    for word_key, split in splits.items():
        frequency = word_freqs[word_key]
        for pair in zip(split[:-1], split[1:], strict=True):
            pair_freqs[pair] += frequency
            where_to_update[pair].add(word_key)
    return dict(pair_freqs), dict(where_to_update)


def _merged_split(split: TokenSequence, pair: TokenPair) -> TokenSequence:
    left, right = pair
    output = []
    index = 0
    while index < len(split):
        if index + 1 < len(split) and split[index : index + 2] == pair:
            output.append(left + right)
            index += 2
        else:
            output.append(split[index])
            index += 1
    return tuple(output)


def _merge_pair(
    pair: TokenPair,
    splits: dict[TokenSequence, TokenSequence],
    word_freqs: Mapping[TokenSequence, int],
    pair_freqs: dict[TokenPair, int],
    queue: list[tuple[int, TokenPair]],
    where_to_update: dict[TokenPair, set[TokenSequence]],
) -> None:
    changes: dict[TokenPair, int] = defaultdict(int)
    word_keys = sorted(where_to_update.get(pair, ()))
    for word_key in word_keys:
        frequency = word_freqs[word_key]
        previous = splits[word_key]
        updated = _merged_split(previous, pair)
        previous_pairs = list(zip(previous[:-1], previous[1:], strict=True))
        updated_pairs = list(zip(updated[:-1], updated[1:], strict=True))

        for old_pair in set(previous_pairs).difference(updated_pairs):
            where_to_update.get(old_pair, set()).discard(word_key)
        for new_pair in set(updated_pairs).difference(previous_pairs):
            where_to_update.setdefault(new_pair, set()).add(word_key)
        for old_pair in previous_pairs:
            changes[old_pair] -= frequency
        for new_pair in updated_pairs:
            changes[new_pair] += frequency
        splits[word_key] = updated

    for changed_pair, delta in changes.items():
        frequency = pair_freqs.get(changed_pair, 0) + delta
        if frequency > 0:
            pair_freqs[changed_pair] = frequency
            heappush(queue, (-frequency, changed_pair))
        else:
            pair_freqs.pop(changed_pair, None)
            where_to_update.pop(changed_pair, None)
    pair_freqs.pop(pair, None)
    where_to_update.pop(pair, None)


def _validate_limits(
    extension_size: int,
    min_frequency: int,
    max_token_length: int | None,
) -> None:
    if extension_size < 0:
        raise ValueError("extension_size cannot be negative")
    if min_frequency <= 0:
        raise ValueError("min_frequency must be positive")
    if max_token_length is not None and max_token_length <= 0:
        raise ValueError("max_token_length must be positive")


def train_from_token_sequences(
    word_freqs: Mapping[TokenSequence, int],
    *,
    base_vocab: Mapping[str, int],
    extension_size: int,
    min_frequency: int = 1,
    max_token_length: int | None = None,
    show_progress: bool = False,
) -> TrainingResult:
    """Train deterministic merge rules from already-tokenized word sequences."""
    _validate_limits(extension_size, min_frequency, max_token_length)
    normalized_frequencies = Counter(
        {
            tuple(sequence): int(frequency)
            for sequence, frequency in word_freqs.items()
            if frequency > 0 and sequence
        }
    )
    if not all(
        all(isinstance(token, str) for token in sequence) for sequence in normalized_frequencies
    ):
        raise TypeError("word sequences must contain token strings")

    splits = {sequence: sequence for sequence in normalized_frequencies}
    pair_freqs, where_to_update = _compute_pair_state(splits, normalized_frequencies)
    queue = [(-frequency, pair) for pair, frequency in pair_freqs.items()]
    queue.sort()

    vocab: dict[str, int] = {}
    merges: list[TokenPair] = []
    rejected_any = False
    reason = "requested_size_reached"
    progress = tqdm(total=extension_size, desc="Training BPE extension", disable=not show_progress)
    try:
        while len(vocab) < extension_size:
            selected = None
            while queue:
                negative_frequency, pair = heappop(queue)
                frequency = -negative_frequency
                if pair_freqs.get(pair) != frequency:
                    continue
                if frequency < min_frequency:
                    reason = "min_frequency"
                    break

                new_token = pair[0] + pair[1]
                invalid_length = max_token_length is not None and len(new_token) > max_token_length
                if invalid_length or new_token in base_vocab or new_token in vocab:
                    rejected_any = True
                    pair_freqs.pop(pair, None)
                    where_to_update.pop(pair, None)
                    continue
                selected = pair
                break

            if selected is None:
                if reason != "min_frequency":
                    reason = "no_valid_candidates" if rejected_any else "empty_pair_queue"
                break

            new_token = selected[0] + selected[1]
            vocab[new_token] = len(vocab)
            merges.append(selected)
            _merge_pair(
                selected,
                splits,
                normalized_frequencies,
                pair_freqs,
                queue,
                where_to_update,
            )
            progress.update(1)
    finally:
        progress.close()

    exhausted = len(vocab) < extension_size
    if not exhausted:
        reason = "requested_size_reached"
    return TrainingResult(
        vocab=vocab,
        merges=tuple(merges),
        pair_freqs=dict(sorted(pair_freqs.items())),
        word_freqs=normalized_frequencies,
        requested_size=extension_size,
        produced_size=len(vocab),
        exhausted=exhausted,
        exhaustion_reason=reason,
    )


def train_continued_bpe(
    tokenizer,
    corpus: Iterable[str],
    extension_size: int,
    *,
    max_token_length: int | None = None,
    min_frequency: int = 1,
    batch_size: int = 1_000,
    show_progress: bool = False,
) -> TrainingResult:
    """Learn at most ``extension_size`` new BPE tokens from a corpus."""
    _validate_limits(extension_size, min_frequency, max_token_length)
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if not callable(get_vocab):
        raise TypeError("tokenizer must provide get_vocab")
    frequencies = group_tokens_and_frequencies(
        corpus,
        tokenizer,
        batch_size=batch_size,
        show_progress=show_progress,
    )
    return train_from_token_sequences(
        frequencies,
        base_vocab=get_vocab(),
        extension_size=extension_size,
        min_frequency=min_frequency,
        max_token_length=max_token_length,
        show_progress=show_progress,
    )
