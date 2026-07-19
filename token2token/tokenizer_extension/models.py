from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch

from token2token.tokenizer_extension.composition import (
    BilingualCandidate,
    CompositionPlan,
    build_composition_plan,
)

InitializationStrategy = Literal[
    "random",
    "global_mean",
    "constituent_mean",
    "length_weighted",
    "mapping_weighted",
]
STRATEGY_ALIASES = {
    "mean": "global_mean",
    "mean_of_constituents": "constituent_mean",
}
VALID_STRATEGIES = {
    "random",
    "global_mean",
    "constituent_mean",
    "length_weighted",
    "mapping_weighted",
}


@dataclass(frozen=True)
class EmbeddingOperation:
    token_id: int
    token: str
    mode: str
    strategy: str
    constituent_ids: tuple[int, ...]
    bilingual_target_ids: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EmbeddingAudit:
    mode: str
    strategy: str
    original_vocab_size: int
    resulting_vocab_size: int
    operations: tuple[EmbeddingOperation, ...]
    preserved_ids: tuple[int, ...]
    removed_tokens: dict[str, int]
    tied_before: bool
    tied_after: bool
    output_initialized: bool
    bias_initialized: bool
    preserved_input_max_error: float
    preserved_output_max_error: float | None
    preserved_bias_max_error: float | None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["operations"] = [operation.to_dict() for operation in self.operations]
        payload["preserved_ids"] = list(self.preserved_ids)
        return payload

    def __getitem__(self, key):
        """Retain dictionary-style access used by early development versions."""
        return self.to_dict()[key]


def _strategy_name(strategy: str) -> InitializationStrategy:
    normalized = STRATEGY_ALIASES.get(strategy, strategy)
    if normalized not in VALID_STRATEGIES:
        choices = ", ".join(sorted(VALID_STRATEGIES))
        raise ValueError(f"unknown initialization strategy {strategy!r}; choose from {choices}")
    return normalized


def _coerce_plan(plan: CompositionPlan | Mapping[str, Any]) -> CompositionPlan:
    if isinstance(plan, CompositionPlan):
        return plan
    if not isinstance(plan, Mapping):
        raise TypeError("composition plan must be a CompositionPlan or mapping")
    candidates = tuple(
        candidate if isinstance(candidate, BilingualCandidate) else BilingualCandidate(**candidate)
        for candidate in plan.get("bilingual_candidates", ())
    )
    return CompositionPlan(
        token=plan["token"],
        new_id=int(plan["new_id"]),
        constituent_ids=tuple(plan.get("constituent_ids", ())),
        constituent_tokens=tuple(plan.get("constituent_tokens", ())),
        character_lengths=tuple(plan.get("character_lengths", ())),
        bilingual_candidates=candidates,
    )


def _validate_weight_matrix(previous_weights: torch.Tensor) -> None:
    if not isinstance(previous_weights, torch.Tensor) or previous_weights.ndim != 2:
        raise ValueError("previous embedding weights must be a rank-2 tensor")
    if previous_weights.shape[1] <= 0:
        raise ValueError("embedding width must be positive")
    if not previous_weights.is_floating_point():
        raise ValueError("previous embedding weights must use a floating dtype")


def _rows(previous_weights: torch.Tensor, ids: tuple[int, ...], label: str):
    if not ids:
        raise ValueError(f"{label} requires at least one constituent ID")
    invalid = [token_id for token_id in ids if token_id < 0 or token_id >= len(previous_weights)]
    if invalid:
        raise ValueError(f"{label} token ID is outside previous weights: {invalid[0]}")
    index = torch.tensor(ids, dtype=torch.long, device=previous_weights.device)
    return previous_weights.index_select(0, index)


def initialize_embedding_row(
    previous_weights: torch.Tensor,
    plan: CompositionPlan | Mapping[str, Any],
    strategy: str,
    *,
    random_seed: int = 0,
    random_mean: float = 0.0,
    random_std: float = 0.02,
) -> torch.Tensor:
    """Calculate one detached initialization row without mutating a model."""
    _validate_weight_matrix(previous_weights)
    plan = _coerce_plan(plan)
    strategy = _strategy_name(strategy)

    if strategy == "random":
        if random_std < 0 or not math.isfinite(random_std):
            raise ValueError("random_std must be finite and non-negative")
        if not math.isfinite(random_mean):
            raise ValueError("random_mean must be finite")
        generator = torch.Generator(device=previous_weights.device)
        generator.manual_seed(random_seed)
        row = torch.randn(
            previous_weights.shape[1],
            dtype=previous_weights.dtype,
            device=previous_weights.device,
            generator=generator,
        )
        row = row * random_std + random_mean
    elif strategy == "global_mean":
        if previous_weights.shape[0] == 0:
            raise ValueError("global_mean requires at least one previous row")
        row = previous_weights.mean(dim=0)
    elif strategy == "constituent_mean":
        row = _rows(previous_weights, plan.constituent_ids, "constituent_mean").mean(dim=0)
    elif strategy == "length_weighted":
        rows = _rows(previous_weights, plan.constituent_ids, "length_weighted")
        if len(plan.character_lengths) != len(plan.constituent_ids):
            raise ValueError("length_weighted requires one length per constituent")
        if not plan.character_lengths or any(length <= 0 for length in plan.character_lengths):
            raise ValueError("length_weighted requires positive character lengths")
        weights = torch.tensor(
            plan.character_lengths,
            dtype=previous_weights.dtype,
            device=previous_weights.device,
        )
        row = (rows * weights.unsqueeze(1)).sum(dim=0) / weights.sum()
    else:
        if not plan.bilingual_candidates:
            raise ValueError("mapping_weighted requires positive bilingual candidates")
        candidate_ids = tuple(candidate.target_id for candidate in plan.bilingual_candidates)
        rows = _rows(previous_weights, candidate_ids, "mapping_weighted")
        raw_weights = tuple(candidate.weight for candidate in plan.bilingual_candidates)
        if any(not math.isfinite(weight) or weight < 0 for weight in raw_weights):
            raise ValueError("mapping_weighted requires finite non-negative weights")
        total = sum(raw_weights)
        if total <= 0:
            raise ValueError("mapping_weighted requires positive total weight")
        weights = torch.tensor(
            raw_weights,
            dtype=previous_weights.dtype,
            device=previous_weights.device,
        )
        row = (rows * weights.unsqueeze(1)).sum(dim=0) / weights.sum()
    return row.detach().clone()


def _initialize_bias(
    previous_bias: torch.Tensor,
    plan: CompositionPlan,
    strategy: str,
    *,
    random_seed: int,
    random_mean: float,
    random_std: float,
) -> torch.Tensor:
    if previous_bias.ndim != 1:
        raise ValueError("previous output bias must be a rank-1 tensor")
    return initialize_embedding_row(
        previous_bias.unsqueeze(1),
        plan,
        strategy,
        random_seed=random_seed,
        random_mean=random_mean,
        random_std=random_std,
    )[0]


def _vocab(tokenizer) -> dict[str, int]:
    vocab = dict(tokenizer.get_vocab())
    if len(vocab.values()) != len(set(vocab.values())):
        raise ValueError("tokenizer vocabulary contains duplicate IDs")
    return vocab


def _max_error(current, previous, ids: tuple[int, ...]) -> float:
    if not ids:
        return 0.0
    index = torch.tensor(ids, dtype=torch.long, device=current.device)
    difference = current.index_select(0, index) - previous.to(current.device).index_select(0, index)
    return float(difference.abs().max().item())


def _resize_embeddings(model, target_size: int) -> None:
    try:
        model.resize_token_embeddings(target_size, mean_resizing=False)
    except TypeError:
        model.resize_token_embeddings(target_size)


def modify_embeddings(
    model,
    old_tokenizer,
    new_tokenizer,
    init_method: str | None = None,
    ignore_size_mismatch: bool = False,
    *,
    composition_plans: Mapping[int, CompositionPlan | Mapping[str, Any]] | None = None,
    strategy: str | None = None,
    random_seed: int = 0,
    random_mean: float = 0.0,
    random_std: float = 0.02,
) -> EmbeddingAudit:
    """Apply validated embedding rows while preserving every unchanged row exactly."""
    if (
        strategy is not None
        and init_method is not None
        and _strategy_name(strategy) != _strategy_name(init_method)
    ):
        raise ValueError("strategy and init_method specify different initializers")
    selected_strategy = _strategy_name(strategy or init_method or "constituent_mean")
    old_vocab = _vocab(old_tokenizer)
    new_vocab = _vocab(new_tokenizer)
    old_by_id = {token_id: token for token, token_id in old_vocab.items()}
    new_by_id = {token_id: token for token, token_id in new_vocab.items()}

    input_embeddings = model.get_input_embeddings()
    if input_embeddings is None or not hasattr(input_embeddings, "weight"):
        raise ValueError("model does not expose input embedding weights")
    previous_input = input_embeddings.weight.detach().clone()
    original_size = previous_input.shape[0]
    target_size = max(new_by_id, default=-1) + 1
    old_tokenizer_size = max(old_by_id, default=-1) + 1
    if not ignore_size_mismatch and old_tokenizer_size != original_size:
        raise ValueError(
            f"model input rows ({original_size}) do not match old tokenizer ID range "
            f"({old_tokenizer_size})"
        )
    if target_size < original_size:
        raise ValueError("shrinking model embeddings is not supported")
    mode = "append" if target_size > original_size else "recycle"

    affected_ids = tuple(
        token_id
        for token_id, token in sorted(new_by_id.items())
        if old_by_id.get(token_id) != token
    )
    preserved_ids = tuple(
        token_id
        for token_id, token in sorted(old_by_id.items())
        if token_id < target_size and new_by_id.get(token_id) == token
    )
    removed_tokens = {
        token: token_id
        for token_id, token in sorted(old_by_id.items())
        if new_by_id.get(token_id) != token
    }

    if composition_plans is None:
        composition_plans = build_composition_plan(
            old_tokenizer,
            {new_by_id[token_id]: token_id for token_id in affected_ids},
        )
    normalized_plans = {
        int(token_id): _coerce_plan(plan) for token_id, plan in composition_plans.items()
    }
    missing_plans = [token_id for token_id in affected_ids if token_id not in normalized_plans]
    if missing_plans:
        raise ValueError(f"missing composition plan for token ID: {missing_plans[0]}")
    for token_id in affected_ids:
        plan = normalized_plans[token_id]
        if plan.new_id != token_id or plan.token != new_by_id[token_id]:
            raise ValueError(f"composition plan does not match new token ID {token_id}")

    output_embeddings = model.get_output_embeddings()
    tied_before = bool(
        output_embeddings is not None
        and output_embeddings.weight.data_ptr() == input_embeddings.weight.data_ptr()
    )
    previous_output = None
    previous_bias = None
    if output_embeddings is not None and not tied_before:
        previous_output = output_embeddings.weight.detach().clone()
        if output_embeddings.bias is not None:
            previous_bias = output_embeddings.bias.detach().clone()
        if not ignore_size_mismatch and previous_output.shape[0] != original_size:
            raise ValueError("untied output rows do not match input embedding rows")

    input_rows = {}
    output_rows = {}
    bias_values = {}
    for token_id in affected_ids:
        plan = normalized_plans[token_id]
        row_seed = random_seed + token_id
        input_rows[token_id] = initialize_embedding_row(
            previous_input,
            plan,
            selected_strategy,
            random_seed=row_seed,
            random_mean=random_mean,
            random_std=random_std,
        )
        if previous_output is not None:
            output_rows[token_id] = initialize_embedding_row(
                previous_output,
                plan,
                selected_strategy,
                random_seed=row_seed,
                random_mean=random_mean,
                random_std=random_std,
            )
        if previous_bias is not None:
            bias_values[token_id] = _initialize_bias(
                previous_bias,
                plan,
                selected_strategy,
                random_seed=row_seed,
                random_mean=random_mean,
                random_std=random_std,
            )

    if target_size != original_size:
        _resize_embeddings(model, target_size)
    current_input = model.get_input_embeddings()
    current_output = model.get_output_embeddings()
    if current_input.weight.shape[0] != target_size:
        raise ValueError("resized input embedding does not match the new tokenizer")
    if previous_output is not None:
        if current_output is None or current_output.weight.shape[0] != target_size:
            raise ValueError("resized output embedding does not match the new tokenizer")
        if previous_bias is not None and (
            current_output.bias is None or current_output.bias.shape[0] != target_size
        ):
            raise ValueError("resized output bias does not match the new tokenizer")

    with torch.no_grad():
        for token_id in preserved_ids:
            current_input.weight[token_id].copy_(previous_input[token_id])
        for token_id, row in input_rows.items():
            current_input.weight[token_id].copy_(row)
        if previous_output is not None:
            for token_id in preserved_ids:
                current_output.weight[token_id].copy_(previous_output[token_id])
            for token_id, row in output_rows.items():
                current_output.weight[token_id].copy_(row)
            if previous_bias is not None:
                for token_id in preserved_ids:
                    current_output.bias[token_id].copy_(previous_bias[token_id])
                for token_id, value in bias_values.items():
                    current_output.bias[token_id].copy_(value)

    if tied_before or getattr(model.config, "tie_word_embeddings", False):
        model.tie_weights()
    current_input = model.get_input_embeddings()
    current_output = model.get_output_embeddings()
    tied_after = bool(
        current_output is not None
        and current_output.weight.data_ptr() == current_input.weight.data_ptr()
    )
    if tied_before and not tied_after:
        raise ValueError("model input/output embeddings were tied but became untied")

    operations = tuple(
        EmbeddingOperation(
            token_id=token_id,
            token=new_by_id[token_id],
            mode=mode,
            strategy=selected_strategy,
            constituent_ids=normalized_plans[token_id].constituent_ids,
            bilingual_target_ids=tuple(
                candidate.target_id for candidate in normalized_plans[token_id].bilingual_candidates
            ),
        )
        for token_id in affected_ids
    )
    input_error = _max_error(current_input.weight.detach(), previous_input, preserved_ids)
    output_error = None
    bias_error = None
    if previous_output is not None:
        output_error = _max_error(current_output.weight.detach(), previous_output, preserved_ids)
    if previous_bias is not None:
        bias_error = _max_error(
            current_output.bias.detach().unsqueeze(1),
            previous_bias.unsqueeze(1),
            preserved_ids,
        )
    return EmbeddingAudit(
        mode=mode,
        strategy=selected_strategy,
        original_vocab_size=original_size,
        resulting_vocab_size=target_size,
        operations=operations,
        preserved_ids=preserved_ids,
        removed_tokens=removed_tokens,
        tied_before=tied_before,
        tied_after=tied_after,
        output_initialized=previous_output is not None,
        bias_initialized=previous_bias is not None,
        preserved_input_max_error=input_error,
        preserved_output_max_error=output_error,
        preserved_bias_max_error=bias_error,
    )


def _modify_embedding_weights(
    model,
    embeddings,
    previous_embedding_weights,
    old_tokenizer,
    new_tokenizer,
    previous_embedding_bias=None,
    init_method=None,
    ignore_size_mismatch=False,
):
    """Compatibility helper for callers that modify one embedding module directly."""
    old_vocab = _vocab(old_tokenizer)
    new_vocab = _vocab(new_tokenizer)
    old_by_id = {token_id: token for token, token_id in old_vocab.items()}
    new_by_id = {token_id: token for token, token_id in new_vocab.items()}
    if not ignore_size_mismatch and embeddings.weight.shape[0] != max(new_by_id) + 1:
        raise ValueError("embedding size does not match new tokenizer")
    affected = {
        token: token_id for token_id, token in new_by_id.items() if old_by_id.get(token_id) != token
    }
    plans = build_composition_plan(old_tokenizer, affected)
    strategy = _strategy_name(init_method or "constituent_mean")
    operations = []
    with torch.no_grad():
        for token_id, token in sorted(old_by_id.items()):
            if new_by_id.get(token_id) == token:
                embeddings.weight[token_id].copy_(previous_embedding_weights[token_id])
                if previous_embedding_bias is not None:
                    embeddings.bias[token_id].copy_(previous_embedding_bias[token_id])
                operations.append(
                    {"type": "copy", "prev_idx": token_id, "idx": token_id, "token": token}
                )
        for token_id, plan in plans.items():
            embeddings.weight[token_id].copy_(
                initialize_embedding_row(previous_embedding_weights, plan, strategy)
            )
            if previous_embedding_bias is not None:
                embeddings.bias[token_id].copy_(
                    _initialize_bias(
                        previous_embedding_bias,
                        plan,
                        strategy,
                        random_seed=token_id,
                        random_mean=0.0,
                        random_std=0.02,
                    )
                )
            operations.append(
                {
                    "type": "initialize",
                    "method": strategy,
                    "idx": token_id,
                    "token": plan.token,
                    "constituents": list(plan.constituent_ids),
                }
            )
    return {
        "operations": sorted(operations, key=lambda operation: operation["idx"]),
        "removed_tokens": {
            token: token_id
            for token_id, token in old_by_id.items()
            if new_by_id.get(token_id) != token
        },
    }
