from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from json import dumps, loads
from pathlib import Path
from typing import Any, Literal

from tokenizers import Tokenizer

from token2token.tokenizer_extension.training import train_continued_bpe
from token2token.utils import add_serbian_normalizer, j_dump

AdaptationMode = Literal["append", "recycle"]


@dataclass(frozen=True)
class TokenAssignment:
    token: str
    token_id: int
    previous_token: str | None
    mode: AdaptationMode


@dataclass(frozen=True)
class AdaptationManifest:
    format_version: int
    mode: AdaptationMode
    script_mode: str
    original_vocab_size: int
    resulting_vocab_size: int
    assignments: tuple[TokenAssignment, ...]
    preserved_tokens: tuple[str, ...]
    removed_tokens: tuple[str, ...]
    added_tokens: tuple[str, ...]
    merges: tuple[tuple[str, str], ...]
    special_ids: tuple[int, ...]
    protected_ids: tuple[int, ...]
    invariant_results: dict[str, bool]
    training: dict[str, Any]
    composition_plans: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["assignments"] = [asdict(item) for item in self.assignments]
        payload["preserved_tokens"] = list(self.preserved_tokens)
        payload["removed_tokens"] = list(self.removed_tokens)
        payload["added_tokens"] = list(self.added_tokens)
        payload["merges"] = [list(pair) for pair in self.merges]
        payload["special_ids"] = list(self.special_ids)
        payload["protected_ids"] = list(self.protected_ids)
        return payload


@dataclass(frozen=True)
class AdaptationResult:
    tokenizer: Any
    manifest: AdaptationManifest
    baseline_tokenizer: Any | None = None
    extended_tokenizer_path: Path | None = None
    baseline_tokenizer_path: Path | None = None
    vocab_map_path: Path | None = None
    manifest_path: Path | None = None
    composition_plan_path: Path | None = None

    @property
    def new_vocab_map(self) -> dict[str, int]:
        return {assignment.token: assignment.token_id for assignment in self.manifest.assignments}


def _backend(tokenizer):
    return getattr(tokenizer, "_tokenizer", tokenizer)


def clone_tokenizer(tokenizer):
    """Clone a raw Tokenizer or a Hugging Face fast tokenizer."""
    backend = Tokenizer.from_str(_backend(tokenizer).to_str())
    if isinstance(tokenizer, Tokenizer):
        return backend
    cloned = copy.deepcopy(tokenizer)
    cloned._tokenizer = backend
    return cloned


def _tokenizer_config(tokenizer) -> dict[str, Any]:
    try:
        config = loads(_backend(tokenizer).to_str())
    except (AttributeError, TypeError, ValueError) as error:
        raise TypeError("tokenizer must expose a serializable fast-tokenizer backend") from error
    model = config.get("model") or {}
    if model.get("type") != "BPE" or not isinstance(model.get("vocab"), dict):
        raise ValueError("tokenizer adaptation requires a BPE tokenizer")
    if model.get("merges") is None:
        model["merges"] = []
    return config


def _replace_backend(template, config):
    try:
        backend = Tokenizer.from_str(dumps(config, ensure_ascii=False))
    except Exception as error:
        raise ValueError(f"adapted tokenizer JSON is invalid: {error}") from error
    if isinstance(template, Tokenizer):
        return backend
    result = copy.deepcopy(template)
    result._tokenizer = backend
    return result


def _full_vocab(tokenizer) -> dict[str, int]:
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if not callable(get_vocab):
        raise TypeError("tokenizer must provide get_vocab")
    return dict(get_vocab())


def _special_ids(tokenizer, config: Mapping[str, Any]) -> set[int]:
    special_ids = set(getattr(tokenizer, "all_special_ids", ()) or ())
    for token in config.get("added_tokens", ()) or ():
        if token.get("special") and isinstance(token.get("id"), int):
            special_ids.add(token["id"])
    return special_ids


def _normalize_new_tokens(
    new_vocab: Mapping[str, int] | Sequence[str], old_vocab: Mapping[str, int]
) -> list[str]:
    tokens = list(new_vocab) if isinstance(new_vocab, Mapping) else list(new_vocab)
    if not all(isinstance(token, str) and token for token in tokens):
        raise ValueError("new tokens must be non-empty strings")
    if len(tokens) != len(set(tokens)):
        raise ValueError("duplicate new tokens are not allowed")
    existing = sorted(set(tokens).intersection(old_vocab))
    if existing:
        raise ValueError(f"new token already exists in the vocabulary: {existing[0]!r}")
    return tokens


def _parse_merge(value) -> tuple[str, str]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        left, right = value
    elif isinstance(value, str):
        pieces = value.split(" ", 1)
        if len(pieces) != 2:
            raise ValueError(f"invalid BPE merge entry: {value!r}")
        left, right = pieces
    else:
        raise ValueError(f"invalid BPE merge entry: {value!r}")
    if not isinstance(left, str) or not isinstance(right, str):
        raise ValueError(f"invalid BPE merge entry: {value!r}")
    return left, right


def _install_merges(
    config: dict[str, Any],
    new_merges: Sequence[tuple[str, str]] | None,
) -> tuple[tuple[str, str], ...]:
    vocab = config["model"]["vocab"]
    existing = []
    for value in config["model"].get("merges") or ():
        pair = _parse_merge(value)
        if pair[0] in vocab and pair[1] in vocab and pair[0] + pair[1] in vocab:
            existing.append(pair)

    additions = []
    known = set(existing)
    for value in new_merges or ():
        pair = _parse_merge(value)
        if pair in known:
            continue
        left, right = pair
        missing = [token for token in (left, right, left + right) if token not in vocab]
        if missing:
            raise ValueError(
                f"new merge {pair!r} refers to token(s) outside the vocabulary: {missing}"
            )
        known.add(pair)
        additions.append(pair)
    config["model"]["merges"] = [list(pair) for pair in (*existing, *additions)]
    return tuple(additions)


def _manifest(
    original,
    adapted,
    *,
    mode: AdaptationMode,
    script_mode: str,
    assignments: Sequence[TokenAssignment],
    merges: tuple[tuple[str, str], ...],
    special_ids: set[int],
    protected_ids: set[int],
    training: Mapping[str, Any] | None = None,
) -> AdaptationManifest:
    old_vocab = _full_vocab(original)
    new_vocab = _full_vocab(adapted)
    removed = tuple(
        assignment.previous_token for assignment in assignments if assignment.previous_token
    )
    removed_set = set(removed)
    preserved = tuple(
        token
        for token, token_id in sorted(old_vocab.items(), key=lambda item: item[1])
        if token not in removed_set and new_vocab.get(token) == token_id
    )
    old_by_id = {token_id: token for token, token_id in old_vocab.items()}
    new_by_id = {token_id: token for token, token_id in new_vocab.items()}
    expected_size = len(old_vocab) + len(assignments) if mode == "append" else len(old_vocab)
    invariants = {
        "unchanged_ids_preserved": all(
            new_vocab.get(token) == token_id
            for token, token_id in old_vocab.items()
            if token not in removed_set
        ),
        "unique_ids": len(new_vocab.values()) == len(set(new_vocab.values())),
        "special_ids_preserved": all(
            old_by_id.get(token_id) == new_by_id.get(token_id) for token_id in special_ids
        ),
        "expected_vocab_size": len(new_vocab) == expected_size,
    }
    if not all(invariants.values()):
        failed = ", ".join(name for name, passed in invariants.items() if not passed)
        raise ValueError(f"tokenizer adaptation invariant failed: {failed}")
    return AdaptationManifest(
        format_version=1,
        mode=mode,
        script_mode=script_mode,
        original_vocab_size=len(old_vocab),
        resulting_vocab_size=len(new_vocab),
        assignments=tuple(assignments),
        preserved_tokens=preserved,
        removed_tokens=removed,
        added_tokens=tuple(assignment.token for assignment in assignments),
        merges=merges,
        special_ids=tuple(sorted(special_ids)),
        protected_ids=tuple(sorted(protected_ids)),
        invariant_results=invariants,
        training=dict(training or {}),
    )


def append_tokens(
    tokenizer,
    new_vocab: Mapping[str, int] | Sequence[str],
    *,
    new_merges: Sequence[tuple[str, str]] | None = None,
    script_mode: str = "preserve",
    protected_ids: Iterable[int] = (),
) -> AdaptationResult:
    """Append BPE tokens while preserving every existing token ID."""
    prepared = add_serbian_normalizer(clone_tokenizer(tokenizer), script_mode)
    config = _tokenizer_config(prepared)
    old_vocab = _full_vocab(tokenizer)
    tokens = _normalize_new_tokens(new_vocab, old_vocab)
    model_vocab = config["model"]["vocab"]
    occupied_ids = set(model_vocab.values())
    occupied_ids.update(
        token["id"]
        for token in config.get("added_tokens", ()) or ()
        if isinstance(token.get("id"), int)
    )
    next_id = max(occupied_ids, default=-1) + 1
    assignments = []
    for token in tokens:
        while next_id in occupied_ids:
            next_id += 1
        model_vocab[token] = next_id
        assignments.append(TokenAssignment(token, next_id, None, "append"))
        occupied_ids.add(next_id)
        next_id += 1
    added_merges = _install_merges(config, new_merges)
    adapted = _replace_backend(prepared, config)
    special_ids = _special_ids(tokenizer, _tokenizer_config(tokenizer))
    protected = set(protected_ids).union(special_ids)
    manifest = _manifest(
        tokenizer,
        adapted,
        mode="append",
        script_mode=script_mode,
        assignments=assignments,
        merges=added_merges,
        special_ids=special_ids,
        protected_ids=protected,
    )
    return AdaptationResult(tokenizer=adapted, manifest=manifest)


def recycle_tokens(
    tokenizer,
    new_vocab: Mapping[str, int] | Sequence[str],
    *,
    recycle_ids: Sequence[int],
    new_merges: Sequence[tuple[str, str]] | None = None,
    script_mode: str = "preserve",
    protected_ids: Iterable[int] = (),
) -> AdaptationResult:
    """Replace explicit model-vocabulary IDs without changing vocabulary size."""
    prepared = add_serbian_normalizer(clone_tokenizer(tokenizer), script_mode)
    config = _tokenizer_config(prepared)
    original_config = _tokenizer_config(tokenizer)
    old_vocab = _full_vocab(tokenizer)
    tokens = _normalize_new_tokens(new_vocab, old_vocab)
    ids = list(recycle_ids)
    if len(ids) != len(set(ids)):
        raise ValueError("recycle_ids must be unique")
    if len(tokens) > len(ids):
        raise ValueError("not enough recycle_ids for the requested new tokens")
    ids = ids[: len(tokens)]
    special_ids = _special_ids(tokenizer, original_config)
    protected = set(protected_ids).union(special_ids)
    blocked = sorted(set(ids).intersection(protected))
    if blocked:
        raise ValueError(f"cannot recycle special or protected token ID: {blocked[0]}")

    model_vocab = config["model"]["vocab"]
    token_by_id = {token_id: token for token, token_id in model_vocab.items()}
    missing_ids = [token_id for token_id in ids if token_id not in token_by_id]
    if missing_ids:
        raise ValueError(f"recycle ID is not in the BPE model vocabulary: {missing_ids[0]}")

    assignments = []
    for token, token_id in zip(tokens, ids, strict=True):
        previous_token = token_by_id[token_id]
        del model_vocab[previous_token]
        model_vocab[token] = token_id
        assignments.append(TokenAssignment(token, token_id, previous_token, "recycle"))

    recycled_id_set = set(ids)
    config["added_tokens"] = [
        token
        for token in config.get("added_tokens", ()) or ()
        if token.get("id") not in recycled_id_set
    ]
    added_merges = _install_merges(config, new_merges)
    adapted = _replace_backend(prepared, config)
    manifest = _manifest(
        tokenizer,
        adapted,
        mode="recycle",
        script_mode=script_mode,
        assignments=assignments,
        merges=added_merges,
        special_ids=special_ids,
        protected_ids=protected,
    )
    return AdaptationResult(tokenizer=adapted, manifest=manifest)


def _save_tokenizer(tokenizer, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    if isinstance(tokenizer, Tokenizer):
        tokenizer.save(str(directory / "tokenizer.json"))
    else:
        tokenizer.save_pretrained(str(directory))


def _training_corpus(source, *, split, text_column, n_lines, script_mode):
    from token2token.utils import ds_iterator, normalize_corpus

    texts = ds_iterator(
        source,
        split=split,
        limit=n_lines,
        text_column=text_column,
    )
    return normalize_corpus(texts, script_mode)


def adapt_tokenizer_workflow(
    model,
    *,
    dataset=None,
    corpus=None,
    split: str = "train",
    text_column: str = "text",
    mode: AdaptationMode = "append",
    script_mode: str = "preserve",
    prune_target: str | None = None,
    recycle_ids: Sequence[int] | None = None,
    protected_ids: Iterable[int] = (),
    extension_size: int | None = None,
    max_token_length: int | None = None,
    min_frequency: int = 1,
    batch_size: int = 1_000,
    savedir=None,
    n_lines: int | None = None,
    no_translit: bool | None = None,
    num_workers: int | None = None,
) -> AdaptationResult:
    """Train, apply, save, and audit an append or recycle adaptation."""
    if mode not in {"append", "recycle"}:
        raise ValueError("mode must be 'append' or 'recycle'")
    if dataset is not None and corpus is not None:
        raise ValueError("provide dataset or corpus, not both")
    source = corpus if corpus is not None else dataset
    if source is None:
        raise ValueError("dataset or corpus is required for tokenizer adaptation")
    if no_translit is not None:
        legacy_mode = "preserve" if no_translit else "latinize"
        if script_mode != "preserve" and script_mode != legacy_mode:
            raise ValueError("no_translit conflicts with script_mode")
        script_mode = legacy_mode

    from token2token.utils import get_savedir, load_hf_tokenizer

    original = load_hf_tokenizer(model)
    baseline = add_serbian_normalizer(clone_tokenizer(original), script_mode)
    protected = set(protected_ids)

    selected_ids = list(recycle_ids or ())
    if mode == "recycle" and not selected_ids:
        if prune_target is None:
            raise ValueError("recycle mode requires recycle_ids or an explicit prune_target")
        from token2token.tokenizer_extension.pruning import select_recyclable_ids

        selected_ids = select_recyclable_ids(
            original,
            prune_target,
            protected_ids=protected,
        )
    if mode == "recycle" and not selected_ids:
        raise ValueError("no recyclable IDs matched the explicit selection policy")

    if extension_size is None:
        if mode == "recycle":
            extension_size = len(selected_ids)
        else:
            raise ValueError("append mode requires extension_size")
    if extension_size <= 0:
        raise ValueError("extension_size must be positive")
    if mode == "recycle":
        extension_size = min(extension_size, len(selected_ids))

    training = train_continued_bpe(
        baseline,
        _training_corpus(
            source,
            split=split,
            text_column=text_column,
            n_lines=n_lines,
            script_mode=script_mode,
        ),
        extension_size,
        max_token_length=max_token_length,
        min_frequency=min_frequency,
        batch_size=batch_size,
    )
    if not training.vocab:
        raise ValueError(f"training produced no new tokens (reason: {training.exhaustion_reason})")

    if mode == "append":
        result = append_tokens(
            original,
            training.vocab,
            new_merges=training.merges,
            script_mode=script_mode,
            protected_ids=protected,
        )
    else:
        result = recycle_tokens(
            original,
            training.vocab,
            recycle_ids=selected_ids[: training.produced_size],
            new_merges=training.merges,
            script_mode=script_mode,
            protected_ids=protected,
        )

    training_metadata = {
        "requested_size": training.requested_size,
        "produced_size": training.produced_size,
        "exhausted": training.exhausted,
        "exhaustion_reason": training.exhaustion_reason,
        "split": split,
        "text_column": text_column,
        "n_lines": n_lines,
        "batch_size": batch_size,
        "min_frequency": min_frequency,
        "max_token_length": max_token_length,
        "num_workers_compatibility_argument": num_workers,
    }
    from token2token.tokenizer_extension.composition import (
        build_composition_plan,
        serialize_composition_plans,
    )

    composition_plans = build_composition_plan(original, result.new_vocab_map)
    manifest = replace(
        result.manifest,
        training=training_metadata,
        composition_plans={
            str(token_id): plan.to_dict() for token_id, plan in sorted(composition_plans.items())
        },
    )
    destination = Path(get_savedir(savedir))
    baseline_path = destination / "my-pruned-tokenizer"
    extended_path = destination / "my-tokenizer"
    vocab_map_path = extended_path / "new_vocab_map.json"
    manifest_path = extended_path / "adaptation_manifest.json"
    composition_plan_path = extended_path / "composition_plan.json"
    _save_tokenizer(baseline, baseline_path)
    _save_tokenizer(result.tokenizer, extended_path)
    j_dump(result.new_vocab_map, vocab_map_path)
    j_dump(manifest.to_dict(), manifest_path)
    serialize_composition_plans(composition_plans, composition_plan_path)
    return replace(
        result,
        manifest=manifest,
        baseline_tokenizer=baseline,
        extended_tokenizer_path=extended_path,
        baseline_tokenizer_path=baseline_path,
        vocab_map_path=vocab_map_path,
        manifest_path=manifest_path,
        composition_plan_path=composition_plan_path,
    )
