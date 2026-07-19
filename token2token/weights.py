from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from json import load
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from token2token.token2token import Token2token
from token2token.tokenizer_extension.composition import (
    BilingualCandidate,
    CompositionPlan,
    build_composition_plan,
    serialize_composition_plans,
)
from token2token.tokenizer_extension.models import EmbeddingAudit, modify_embeddings
from token2token.utils import get_savedir, j_dump, j_read


@dataclass(frozen=True)
class TransformationResult:
    model: Any
    tokenizer: Any
    embedding_audit: EmbeddingAudit
    output_dir: Path
    embedding_audit_path: Path
    transformation_manifest_path: Path
    composition_plan_path: Path
    reload_verified: bool
    forward_verified: bool
    forward_shape: tuple[int, ...] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_dir": str(self.output_dir),
            "embedding_audit_path": str(self.embedding_audit_path),
            "transformation_manifest_path": str(self.transformation_manifest_path),
            "composition_plan_path": str(self.composition_plan_path),
            "reload_verified": self.reload_verified,
            "forward_verified": self.forward_verified,
            "forward_shape": list(self.forward_shape) if self.forward_shape else None,
            "embedding_audit": self.embedding_audit.to_dict(),
        }


def _load_model(model):
    if model is None:
        raise ValueError("model is required")
    if isinstance(model, (str, Path)):
        return AutoModelForCausalLM.from_pretrained(str(model))
    if not callable(getattr(model, "save_pretrained", None)):
        raise TypeError("model must be a pretrained identifier or Transformers model")
    return model


def _load_tokenizer(tokenizer, label: str):
    if tokenizer is None:
        return None
    if isinstance(tokenizer, (str, Path)):
        try:
            return AutoTokenizer.from_pretrained(str(tokenizer))
        except Exception as error:
            raise ValueError(f"could not load {label} from {tokenizer}: {error}") from error
    if not callable(getattr(tokenizer, "get_vocab", None)):
        raise TypeError(f"{label} must be a pretrained identifier or tokenizer object")
    return tokenizer


def _plans_from_json(path: str | Path) -> dict[int, Mapping[str, Any]]:
    with Path(path).open(encoding="utf-8") as input_file:
        payload = load(input_file)
    entries = payload.get("plans") if isinstance(payload, Mapping) else None
    if not isinstance(entries, list):
        raise ValueError(f"composition plan JSON has no plans list: {path}")
    return {int(entry["new_id"]): entry for entry in entries}


def _manifest_plans(adaptation) -> dict[int, Mapping[str, Any]]:
    manifest = getattr(adaptation, "manifest", None)
    payload = getattr(manifest, "composition_plans", None)
    if not payload:
        return {}
    return {int(token_id): plan for token_id, plan in payload.items()}


def _resolve_adaptation(adaptation, extended_tokenizer_path):
    if adaptation is None:
        return None, extended_tokenizer_path
    if isinstance(adaptation, (str, Path)):
        return None, adaptation
    tokenizer = getattr(adaptation, "tokenizer", None)
    if tokenizer is None:
        raise TypeError("adaptation must be an AdaptationResult or tokenizer directory")
    return adaptation, extended_tokenizer_path


def _resolve_mapping(
    mapping,
    *,
    strategy,
    lang1,
    lang2,
    new_tokenizer,
    original_tokenizer,
    datapref,
    split,
    column1,
    column2,
    n_lines,
    num_workers,
    savedir,
):
    if isinstance(mapping, (str, Path)):
        mapping = Token2token.load(path=mapping)
    if mapping is not None or strategy != "mapping_weighted":
        return mapping
    if not lang1 or not lang2:
        return None
    return Token2token.make(
        lang1,
        lang2,
        new_tokenizer,
        original_tokenizer,
        datapref=datapref,
        column1=column1,
        column2=column2,
        split=split,
        n_lines=n_lines or 1_000_000,
        num_workers=num_workers,
        savedir=savedir,
    )


def _new_token_map(old_tokenizer, new_tokenizer) -> dict[str, int]:
    old_by_id = {token_id: token for token, token_id in old_tokenizer.get_vocab().items()}
    return {
        token: token_id
        for token, token_id in new_tokenizer.get_vocab().items()
        if old_by_id.get(token_id) != token
    }


def _coerce_composition_plan(plan) -> CompositionPlan:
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


def _verify_saved_transformation(output_dir: Path, sample_text: str):
    reloaded_tokenizer = AutoTokenizer.from_pretrained(str(output_dir))
    reloaded_model = AutoModelForCausalLM.from_pretrained(str(output_dir))
    encoded = reloaded_tokenizer(
        sample_text,
        return_tensors="pt",
        add_special_tokens=False,
    )
    if encoded["input_ids"].numel() == 0:
        raise ValueError("verification sample produced no input token IDs")
    with torch.no_grad():
        output = reloaded_model(**encoded)
    if output.logits.ndim != 3 or output.logits.shape[-1] != len(
        reloaded_model.get_input_embeddings().weight
    ):
        raise ValueError("reloaded model produced an invalid logits shape")
    if output.logits.requires_grad:
        raise ValueError("verification forward pass unexpectedly retained gradients")
    return tuple(output.logits.shape)


def id_mapping_mean(pruned_tokenizer, extended_tokenizer, new_vocab_map):
    plans = build_composition_plan(pruned_tokenizer, new_vocab_map)
    return {token_id: list(plan.constituent_ids) for token_id, plan in plans.items()}


def extract_old_vocab(t2t, new_vocab_map):
    return {
        token: token_id
        for token, token_id in t2t.token2x.items()
        if token not in t2t.token2y and token not in new_vocab_map
    }


def extract_mapping(t2t, new_vocab_map):
    id_map = {}
    for token_id in new_vocab_map.values():
        targets = t2t.x2ys.get(token_id, ())
        if targets:
            id_map[token_id] = [targets[0][0]]
    return id_map


def id_mapping(tokenizer, extended_tokenizer, t2t, no_overlap=None):
    del no_overlap
    changed = _new_token_map(tokenizer, extended_tokenizer)
    return extract_mapping(t2t, changed)


def extract_weights_at_idx(*_args, **_kwargs):
    raise NotImplementedError(
        "extract_weights_at_idx was an empty stub; use model embedding weights directly"
    )


def reinitialize_weights(
    lang1: str | None = None,
    lang2: str | None = None,
    model=None,
    extended_tokenizer_path: str | Path | None = None,
    pruned_tokenizer_path: str | Path | None = None,
    new_vocab_map_path: str | Path | None = None,
    datapref=None,
    split: str = "train",
    column1: str | None = None,
    column2: str | None = None,
    reinitialize_old: bool = False,
    no_overlap: str | None = "en",
    num_workers: int = 8,
    savedir=None,
    *,
    original_tokenizer=None,
    new_tokenizer=None,
    adaptation=None,
    composition_plans=None,
    initialization_strategy: str = "constituent_mean",
    output_dir=None,
    mapping=None,
    n_lines: int | None = None,
    sample_text: str | None = None,
    verify_reload: bool = True,
    random_seed: int = 0,
    random_mean: float = 0.0,
    random_std: float = 0.02,
) -> TransformationResult:
    """Initialize adapted-token rows and save a reloadable causal language model."""
    if reinitialize_old:
        raise ValueError(
            "reinitialize_old is no longer implicit; provide explicit tokenizer assignments "
            "and composition plans"
        )
    model_object = _load_model(model)
    adaptation, extended_tokenizer_path = _resolve_adaptation(adaptation, extended_tokenizer_path)

    if original_tokenizer is None and adaptation is not None:
        original_tokenizer = getattr(adaptation, "baseline_tokenizer", None)
    if original_tokenizer is None:
        original_tokenizer = pruned_tokenizer_path
    if original_tokenizer is None and isinstance(model, (str, Path)):
        original_tokenizer = model
    original_tokenizer = _load_tokenizer(original_tokenizer, "original tokenizer")
    if original_tokenizer is None:
        raise ValueError(
            "original tokenizer is required via original_tokenizer, "
            "pruned_tokenizer_path, adaptation, or model identifier"
        )

    if new_tokenizer is None and adaptation is not None:
        new_tokenizer = adaptation.tokenizer
    if new_tokenizer is None:
        new_tokenizer = extended_tokenizer_path
    new_tokenizer = _load_tokenizer(new_tokenizer, "adapted tokenizer")
    if new_tokenizer is None:
        raise ValueError(
            "adapted tokenizer is required via new_tokenizer, adaptation, "
            "or extended_tokenizer_path"
        )

    new_token_map = _new_token_map(original_tokenizer, new_tokenizer)
    if new_vocab_map_path is not None:
        declared_map = {
            token: int(token_id) for token, token_id in j_read(new_vocab_map_path).items()
        }
        if declared_map != new_token_map:
            raise ValueError("new_vocab_map_path does not match the tokenizer ID changes")

    resolved_mapping = _resolve_mapping(
        mapping,
        strategy=initialization_strategy,
        lang1=lang1,
        lang2=lang2,
        new_tokenizer=new_tokenizer,
        original_tokenizer=original_tokenizer,
        datapref=datapref,
        split=split,
        column1=column1,
        column2=column2,
        n_lines=n_lines,
        num_workers=num_workers,
        savedir=savedir,
    )
    if isinstance(composition_plans, (str, Path)):
        composition_plans = _plans_from_json(composition_plans)
    if composition_plans is None and adaptation is not None:
        composition_plans = _manifest_plans(adaptation)
    if not composition_plans or resolved_mapping is not None:
        composition_plans = build_composition_plan(
            original_tokenizer,
            new_token_map,
            bilingual_mapping=resolved_mapping,
        )

    audit = modify_embeddings(
        model_object,
        original_tokenizer,
        new_tokenizer,
        composition_plans=composition_plans,
        strategy=initialization_strategy,
        random_seed=random_seed,
        random_mean=random_mean,
        random_std=random_std,
    )

    destination = Path(output_dir or savedir or Path(get_savedir()) / "transformed-model")
    destination.mkdir(parents=True, exist_ok=True)
    if not callable(getattr(new_tokenizer, "save_pretrained", None)):
        raise TypeError("adapted tokenizer must support save_pretrained for AutoTokenizer reload")
    model_object.save_pretrained(str(destination))
    new_tokenizer.save_pretrained(str(destination))
    embedding_audit_path = destination / "embedding_audit.json"
    composition_plan_path = destination / "composition_plan.json"
    transformation_manifest_path = destination / "transformation_manifest.json"
    j_dump(audit.to_dict(), embedding_audit_path)
    normalized_plans = {
        int(token_id): _coerce_composition_plan(plan)
        for token_id, plan in composition_plans.items()
    }
    serialize_composition_plans(normalized_plans, composition_plan_path)

    reload_verified = False
    forward_verified = False
    forward_shape = None
    if verify_reload:
        verification_text = sample_text or next(iter(new_token_map), "test")
        forward_shape = _verify_saved_transformation(destination, verification_text)
        reload_verified = True
        forward_verified = True

    manifest = {
        "format_version": 1,
        "model_class": type(model_object).__name__,
        "tokenizer_class": type(new_tokenizer).__name__,
        "initialization_strategy": audit.strategy,
        "mode": audit.mode,
        "reload_verified": reload_verified,
        "forward_verified": forward_verified,
        "forward_shape": list(forward_shape) if forward_shape else None,
        "lang1": lang1,
        "lang2": lang2,
        "dataset": datapref if isinstance(datapref, str) else None,
        "split": split,
        "column1": column1,
        "column2": column2,
        "n_lines": n_lines,
        "no_overlap": no_overlap,
        "num_workers": num_workers,
        "new_vocab_map_path": str(new_vocab_map_path) if new_vocab_map_path else None,
    }
    j_dump(manifest, transformation_manifest_path)
    return TransformationResult(
        model=model_object,
        tokenizer=new_tokenizer,
        embedding_audit=audit,
        output_dir=destination,
        embedding_audit_path=embedding_audit_path,
        transformation_manifest_path=transformation_manifest_path,
        composition_plan_path=composition_plan_path,
        reload_verified=reload_verified,
        forward_verified=forward_verified,
        forward_shape=forward_shape,
    )
