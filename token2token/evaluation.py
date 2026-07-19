from __future__ import annotations

import json
import statistics
import time
from collections.abc import Iterable, Mapping
from json import loads
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as functional

from token2token.tokenizer_extension.composition import (
    BilingualCandidate,
    CompositionPlan,
)
from token2token.utils import j_dump


def _backend(tokenizer):
    return getattr(tokenizer, "_tokenizer", tokenizer)


def _encode_ids(tokenizer, text: str) -> tuple[int, ...]:
    try:
        encoding = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        encoding = tokenizer.encode(text)
    ids = encoding.ids if hasattr(encoding, "ids") else encoding
    return tuple(int(token_id) for token_id in ids)


def _decode(tokenizer, token_ids: tuple[int, ...]) -> str:
    try:
        return tokenizer.decode(list(token_ids), skip_special_tokens=False)
    except TypeError:
        return tokenizer.decode(list(token_ids))


def _normalized_text(tokenizer, text: str) -> str:
    normalizer = getattr(_backend(tokenizer), "normalizer", None)
    if normalizer is None:
        return text
    return normalizer.normalize_str(text)


def _unknown_ids(tokenizer) -> set[int]:
    result = set()
    unknown_id = getattr(tokenizer, "unk_token_id", None)
    if isinstance(unknown_id, int):
        result.add(unknown_id)
    try:
        config = loads(_backend(tokenizer).to_str())
    except (AttributeError, TypeError, ValueError):
        return result
    unknown_token = (config.get("model") or {}).get("unk_token")
    if unknown_token:
        token_id = _backend(tokenizer).token_to_id(unknown_token)
        if token_id is not None:
            result.add(token_id)
    return result


def _validate_texts(texts: Iterable[str]) -> list[str]:
    result = list(texts)
    if not result:
        raise ValueError("evaluation requires at least one text")
    if not all(isinstance(text, str) and text for text in result):
        raise ValueError("evaluation texts must be non-empty strings")
    return result


def evaluate_tokenizer(
    tokenizer,
    texts: Iterable[str],
    *,
    baseline=None,
    warmup: int = 1,
    repeats: int = 3,
) -> dict[str, Any]:
    """Measure deterministic tokenization behavior and separately timed throughput."""
    texts = _validate_texts(texts)
    if warmup < 0:
        raise ValueError("warmup cannot be negative")
    if repeats <= 0:
        raise ValueError("repeats must be positive")

    encoded = [_encode_ids(tokenizer, text) for text in texts]
    token_count = sum(len(token_ids) for token_ids in encoded)
    if token_count <= 0:
        raise ValueError("tokenizer produced no token IDs for the evaluation texts")
    word_count = sum(len(text.split()) for text in texts)
    character_count = sum(sum(1 for character in text if not character.isspace()) for text in texts)
    unknown_ids = _unknown_ids(tokenizer)
    unknown_count = sum(token_id in unknown_ids for token_ids in encoded for token_id in token_ids)
    unique_ids = {token_id for token_ids in encoded for token_id in token_ids}
    vocabulary_size = len(tokenizer.get_vocab())
    round_trip_count = sum(
        _decode(tokenizer, token_ids) == _normalized_text(tokenizer, text)
        for text, token_ids in zip(texts, encoded, strict=True)
    )
    baseline_drift = None
    if baseline is not None:
        baseline_encoded = [_encode_ids(baseline, text) for text in texts]
        baseline_drift = sum(
            current != previous for current, previous in zip(encoded, baseline_encoded, strict=True)
        ) / len(texts)

    for _ in range(warmup):
        for text in texts:
            _encode_ids(tokenizer, text)
    durations = []
    for _ in range(repeats):
        started = time.perf_counter()
        for text in texts:
            _encode_ids(tokenizer, text)
        durations.append(max(time.perf_counter() - started, torch.finfo(torch.float64).eps))
    median_seconds = statistics.median(durations)

    return {
        "format_version": 1,
        "tokenizer_class": type(tokenizer).__name__,
        "correctness": {
            "text_count": len(texts),
            "word_count": word_count,
            "character_count": character_count,
            "token_count": token_count,
            "unknown_count": unknown_count,
            "unique_token_count": len(unique_ids),
            "vocabulary_size": vocabulary_size,
            "fertility": token_count / word_count if word_count else 0.0,
            "characters_per_token": character_count / token_count,
            "unknown_rate": unknown_count / token_count,
            "round_trip_rate": round_trip_count / len(texts),
            "vocabulary_usage_rate": len(unique_ids) / vocabulary_size if vocabulary_size else 0.0,
            "baseline_tokenization_drift_rate": baseline_drift,
        },
        "timing": {
            "warmup": warmup,
            "repeats": repeats,
            "seconds": {
                "minimum": min(durations),
                "median": median_seconds,
                "maximum": max(durations),
            },
            "tokens_per_second_median": token_count / median_seconds,
            "texts_per_second_median": len(texts) / median_seconds,
        },
        "caveat": (
            "Tokenization and timing metrics are structural measurements; "
            "they do not establish downstream linguistic quality."
        ),
    }


def load_evaluation_texts(path: str | Path) -> list[str]:
    """Load plain lines or JSONL records with text, Latin, and Cyrillic fields."""
    input_path = Path(path)
    texts = []
    with input_path.open(encoding="utf-8") as input_file:
        for line_number, raw_line in enumerate(input_file, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                texts.append(line)
                continue
            if isinstance(record, str):
                texts.append(record)
                continue
            if not isinstance(record, Mapping):
                raise ValueError(f"unsupported evaluation record at line {line_number}")
            values = [record[key] for key in ("text", "latin", "cyrillic") if key in record]
            if not values or not all(isinstance(value, str) and value for value in values):
                raise ValueError(f"evaluation record has no usable text at line {line_number}")
            texts.extend(values)
    return _validate_texts(texts)


def save_evaluation_json(result: Mapping[str, Any], path: str | Path) -> Path:
    output_path = Path(path)
    j_dump(dict(result), output_path)
    return output_path


def _display_name(name: str) -> str:
    return name.replace("_", " ").title()


def render_evaluation_markdown(
    result: Mapping[str, Any], *, title: str = "Tokenizer Evaluation"
) -> str:
    correctness = result["correctness"]
    timing = result["timing"]
    lines = [f"# {title}", "", "## Correctness", ""]
    for name, value in correctness.items():
        lines.append(f"- **{_display_name(name)}:** {value}")
    lines.extend(["", "## Timing", ""])
    seconds = timing["seconds"]
    lines.extend(
        [
            f"- **Warmup runs:** {timing['warmup']}",
            f"- **Measured runs:** {timing['repeats']}",
            f"- **Median seconds:** {seconds['median']}",
            f"- **Range seconds:** {seconds['minimum']} to {seconds['maximum']}",
            f"- **Median tokens/second:** {timing['tokens_per_second_median']}",
            f"- **Median texts/second:** {timing['texts_per_second_median']}",
            "",
            ("These structural measurements do not establish downstream linguistic quality."),
            "",
        ]
    )
    return "\n".join(lines)


def _coerce_plan(plan) -> CompositionPlan:
    if isinstance(plan, CompositionPlan):
        return plan
    return CompositionPlan(
        token=plan["token"],
        new_id=int(plan["new_id"]),
        constituent_ids=tuple(plan.get("constituent_ids", ())),
        constituent_tokens=tuple(plan.get("constituent_tokens", ())),
        character_lengths=tuple(plan.get("character_lengths", ())),
        bilingual_candidates=tuple(
            candidate
            if isinstance(candidate, BilingualCandidate)
            else BilingualCandidate(**candidate)
            for candidate in plan.get("bilingual_candidates", ())
        ),
    )


def evaluate_embedding_initialization(
    previous_weights: torch.Tensor,
    current_weights: torch.Tensor,
    composition_plans: Mapping[int, CompositionPlan | Mapping[str, Any]],
    *,
    preserved_ids: Iterable[int],
    strategy: str,
    reload_verified: bool | None = None,
    forward_verified: bool | None = None,
) -> dict[str, Any]:
    """Report structural row diagnostics without making a linguistic claim."""
    if previous_weights.ndim != 2 or current_weights.ndim != 2:
        raise ValueError("embedding weights must be rank-2 tensors")
    if previous_weights.shape[1] != current_weights.shape[1]:
        raise ValueError("embedding widths do not match")
    preserved_ids = tuple(sorted(set(int(token_id) for token_id in preserved_ids)))
    invalid_preserved = [
        token_id
        for token_id in preserved_ids
        if token_id < 0
        or token_id >= previous_weights.shape[0]
        or token_id >= current_weights.shape[0]
    ]
    if invalid_preserved:
        raise ValueError(f"preserved token ID is outside the weights: {invalid_preserved[0]}")
    previous_on_current_device = previous_weights.to(current_weights.device)
    if preserved_ids:
        index = torch.tensor(preserved_ids, dtype=torch.long, device=current_weights.device)
        preserved_error = float(
            (
                current_weights.index_select(0, index)
                - previous_on_current_device.index_select(0, index)
            )
            .abs()
            .max()
            .item()
        )
    else:
        preserved_error = 0.0

    rows = []
    for token_id, raw_plan in sorted(composition_plans.items()):
        plan = _coerce_plan(raw_plan)
        if token_id != plan.new_id or token_id >= current_weights.shape[0]:
            raise ValueError(f"invalid composition plan token ID: {token_id}")
        if not plan.constituent_ids:
            raise ValueError(f"composition plan has no constituents: {token_id}")
        invalid = [
            constituent_id
            for constituent_id in plan.constituent_ids
            if constituent_id < 0 or constituent_id >= previous_weights.shape[0]
        ]
        if invalid:
            raise ValueError(f"constituent ID is outside previous weights: {invalid[0]}")
        index = torch.tensor(plan.constituent_ids, dtype=torch.long, device=current_weights.device)
        constituent_mean = previous_on_current_device.index_select(0, index).mean(dim=0)
        current_row = current_weights[token_id]
        if current_row.norm() == 0 or constituent_mean.norm() == 0:
            cosine = 0.0
        else:
            cosine = float(
                functional.cosine_similarity(
                    current_row.unsqueeze(0), constituent_mean.unsqueeze(0)
                ).item()
            )
        rows.append(
            {
                "token": plan.token,
                "token_id": token_id,
                "row_norm": float(current_row.norm().item()),
                "constituent_mean_norm": float(constituent_mean.norm().item()),
                "cosine_to_constituent_mean": cosine,
            }
        )
    return {
        "evidence_type": "structural",
        "linguistic_quality_claim": False,
        "strategy": strategy,
        "preserved_row_max_error": preserved_error,
        "new_rows": rows,
        "reload_verified": reload_verified,
        "forward_verified": forward_verified,
    }
