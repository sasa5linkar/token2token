from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from json import loads
from pathlib import Path
from typing import Any

from token2token.utils import j_dump


@dataclass(frozen=True)
class BilingualCandidate:
    target_id: int
    target_token: str
    weight: float


@dataclass(frozen=True)
class CompositionPlan:
    token: str
    new_id: int
    constituent_ids: tuple[int, ...]
    constituent_tokens: tuple[str, ...]
    character_lengths: tuple[int, ...]
    bilingual_candidates: tuple[BilingualCandidate, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "token": self.token,
            "new_id": self.new_id,
            "constituent_ids": list(self.constituent_ids),
            "constituent_tokens": list(self.constituent_tokens),
            "character_lengths": list(self.character_lengths),
            "bilingual_candidates": [asdict(candidate) for candidate in self.bilingual_candidates],
        }


def _backend(tokenizer):
    return getattr(tokenizer, "_tokenizer", tokenizer)


def _config(tokenizer) -> dict[str, Any]:
    try:
        return loads(_backend(tokenizer).to_str())
    except (AttributeError, TypeError, ValueError) as error:
        raise TypeError("tokenizer must expose a serializable fast-tokenizer backend") from error


def _encode_ids(tokenizer, text: str) -> tuple[int, ...]:
    try:
        encoding = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        encoding = tokenizer.encode(text)
    ids = encoding.ids if hasattr(encoding, "ids") else encoding
    return tuple(int(token_id) for token_id in ids)


def _special_and_unknown_ids(tokenizer, config) -> tuple[set[int], set[int]]:
    special_ids = set(getattr(tokenizer, "all_special_ids", ()) or ())
    special_ids.update(
        token["id"]
        for token in config.get("added_tokens", ()) or ()
        if token.get("special") and isinstance(token.get("id"), int)
    )
    unknown_ids = set()
    unknown_id = getattr(tokenizer, "unk_token_id", None)
    if isinstance(unknown_id, int):
        unknown_ids.add(unknown_id)
    unknown_token = (config.get("model") or {}).get("unk_token")
    if unknown_token:
        token_id = _backend(tokenizer).token_to_id(unknown_token)
        if token_id is not None:
            unknown_ids.add(token_id)
    return special_ids, unknown_ids


def _mapping_entries(mapping, token: str, new_id: int):
    if mapping is None:
        return (), None
    if hasattr(mapping, "x2ys"):
        return mapping.x2ys.get(new_id, ()), getattr(mapping, "y2token", None)
    if isinstance(mapping, Mapping):
        entries = mapping.get(token)
        if entries is None:
            entries = mapping.get(new_id, mapping.get(str(new_id), ()))
        return entries, None
    raise TypeError("bilingual_mapping must be a mapping or Token2token-like object")


def _candidate_pairs(entries):
    if isinstance(entries, Mapping):
        yield from entries.items()
        return
    for entry in entries or ():
        if isinstance(entry, Mapping):
            if len(entry) == 1:
                yield next(iter(entry.items()))
        elif isinstance(entry, (list, tuple)) and len(entry) == 2:
            yield entry[0], entry[1]


def _bilingual_candidates(
    mapping,
    token: str,
    new_id: int,
    old_vocab: Mapping[str, int],
    id_to_token: Mapping[int, str],
    invalid_ids: set[int],
) -> tuple[BilingualCandidate, ...]:
    entries, mapping_id_to_token = _mapping_entries(mapping, token, new_id)
    valid_ids = set(old_vocab.values()).difference(invalid_ids)
    combined: dict[int, float] = defaultdict(float)
    for target, raw_weight in _candidate_pairs(entries):
        if isinstance(target, str):
            target_id = old_vocab.get(target)
        elif isinstance(target, int):
            target_id = target
        else:
            continue
        try:
            weight = float(raw_weight)
        except (TypeError, ValueError):
            continue
        if target_id not in valid_ids or not math.isfinite(weight) or weight <= 0:
            continue
        combined[target_id] += weight
    total = sum(combined.values())
    if total <= 0:
        return ()
    candidates = []
    for target_id in sorted(combined):
        target_token = id_to_token.get(target_id)
        if target_token is None and mapping_id_to_token is not None:
            target_token = mapping_id_to_token.get(target_id)
        if target_token is None:
            continue
        candidates.append(
            BilingualCandidate(
                target_id=target_id,
                target_token=target_token,
                weight=combined[target_id] / total,
            )
        )
    normalized_total = sum(candidate.weight for candidate in candidates)
    if normalized_total <= 0:
        return ()
    return tuple(
        BilingualCandidate(
            candidate.target_id,
            candidate.target_token,
            candidate.weight / normalized_total,
        )
        for candidate in candidates
    )


def _character_length(tokenizer, token_id: int, fallback: str) -> int:
    try:
        decoded = _backend(tokenizer).decode([token_id], skip_special_tokens=False)
    except TypeError:
        decoded = _backend(tokenizer).decode([token_id])
    return max(1, len(decoded or fallback))


def build_composition_plan(
    old_tokenizer,
    new_token_to_id: Mapping[str, int],
    *,
    bilingual_mapping=None,
) -> dict[int, CompositionPlan]:
    """Resolve each proposed token through the complete original tokenizer pipeline."""
    if not isinstance(new_token_to_id, Mapping):
        raise TypeError("new_token_to_id must be a mapping")
    if len(set(new_token_to_id.values())) != len(new_token_to_id):
        raise ValueError("new token IDs must be unique")

    old_vocab = dict(old_tokenizer.get_vocab())
    id_to_token = {token_id: token for token, token_id in old_vocab.items()}
    config = _config(old_tokenizer)
    special_ids, unknown_ids = _special_and_unknown_ids(old_tokenizer, config)
    new_ids = set(new_token_to_id.values())
    plans = {}
    for token, new_id in sorted(new_token_to_id.items(), key=lambda item: item[1]):
        if not isinstance(token, str) or not token:
            raise ValueError("composition tokens must be non-empty strings")
        if not isinstance(new_id, int) or new_id < 0:
            raise ValueError("new token IDs must be non-negative integers")
        constituent_ids = _encode_ids(old_tokenizer, token)
        if not constituent_ids:
            raise ValueError(f"token {token!r} has an empty constituent encoding")
        if unknown_ids and set(constituent_ids).issubset(unknown_ids):
            raise ValueError(f"token {token!r} has an unknown-only constituent encoding")
        recursive_ids = set(constituent_ids).intersection(new_ids)
        if recursive_ids:
            raise ValueError(
                f"token {token!r} constituent encoding contains a new-token ID: "
                f"{min(recursive_ids)}"
            )
        invalid_specials = set(constituent_ids).intersection(special_ids)
        if invalid_specials:
            raise ValueError(
                f"token {token!r} constituent encoding contains a special token ID: "
                f"{min(invalid_specials)}"
            )
        missing_ids = [token_id for token_id in constituent_ids if token_id not in id_to_token]
        if missing_ids:
            raise ValueError(
                f"token {token!r} constituent ID is outside the old vocabulary: {missing_ids[0]}"
            )
        constituent_tokens = tuple(id_to_token[token_id] for token_id in constituent_ids)
        character_lengths = tuple(
            _character_length(old_tokenizer, token_id, constituent_token)
            for token_id, constituent_token in zip(constituent_ids, constituent_tokens, strict=True)
        )
        candidates = _bilingual_candidates(
            bilingual_mapping,
            token,
            new_id,
            old_vocab,
            id_to_token,
            special_ids,
        )
        plans[new_id] = CompositionPlan(
            token=token,
            new_id=new_id,
            constituent_ids=constituent_ids,
            constituent_tokens=constituent_tokens,
            character_lengths=character_lengths,
            bilingual_candidates=candidates,
        )
    return plans


def composition_plans_to_dict(plans: Mapping[int, CompositionPlan]) -> dict[str, Any]:
    return {
        "format_version": 1,
        "plans": [plans[token_id].to_dict() for token_id in sorted(plans)],
    }


def serialize_composition_plans(plans: Mapping[int, CompositionPlan], path: str | Path) -> Path:
    output_path = Path(path)
    j_dump(composition_plans_to_dict(plans), output_path)
    return output_path
