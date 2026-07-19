from __future__ import annotations

import re
from collections.abc import Iterable

from token2token.utils import load_hf_tokenizer

patterns = {
    "zh": re.compile("[\u4e00-\u9fff\u3400-\u4dbf]"),
    "cyr": re.compile("[\u0400-\u04ff\u0500-\u052f]"),
    "both": re.compile("[\u4e00-\u9fff\u3400-\u4dbf\u0400-\u04ff\u0500-\u052f]"),
    "all": re.compile("[\\s\\S]"),
}


def _backend(tokenizer):
    return getattr(tokenizer, "_tokenizer", tokenizer)


def _special_ids(tokenizer) -> set[int]:
    from json import loads

    config = loads(_backend(tokenizer).to_str())
    result = set(getattr(tokenizer, "all_special_ids", ()) or ())
    result.update(
        token["id"]
        for token in config.get("added_tokens", ()) or ()
        if token.get("special") and isinstance(token.get("id"), int)
    )
    return result


def select_recyclable_ids(
    tokenizer,
    prune_target: str,
    *,
    protected_ids: Iterable[int] = (),
    limit: int | None = None,
) -> list[int]:
    """Select matching BPE model IDs only under an explicit script policy."""
    if prune_target not in patterns:
        choices = ", ".join(patterns)
        raise ValueError(f"prune_target must be one of: {choices}")
    if limit is not None and limit < 0:
        raise ValueError("limit cannot be negative")

    from json import loads

    config = loads(_backend(tokenizer).to_str())
    model = config.get("model") or {}
    if model.get("type") != "BPE":
        raise ValueError("tokenizer pruning requires a BPE tokenizer")
    protected = set(protected_ids).union(_special_ids(tokenizer))
    matcher = patterns[prune_target]
    selected = []
    for token, token_id in sorted(model["vocab"].items(), key=lambda item: item[1]):
        if token_id in protected:
            continue
        try:
            decoded = _backend(tokenizer).decode([token_id], skip_special_tokens=False)
        except TypeError:
            decoded = _backend(tokenizer).decode([token_id])
        if matcher.search(decoded or token):
            selected.append(token_id)
            if limit is not None and len(selected) >= limit:
                break
    return selected


def prune_tokenizer(tokenizer_name, prune_target="both", no_translit=False):
    """Compatibility wrapper that replaces explicitly selected IDs with placeholders."""
    from token2token.tokenizer_extension.adaptation import recycle_tokens

    tokenizer = load_hf_tokenizer(tokenizer_name)
    selected_ids = select_recyclable_ids(tokenizer, prune_target)
    vocab = tokenizer.get_vocab()
    token_by_id = {token_id: token for token, token_id in vocab.items()}
    removed_map = {token_by_id[token_id]: token_id for token_id in selected_ids}
    placeholders = [f"<redacted_{index}>" for index in range(len(selected_ids))]
    result = recycle_tokens(
        tokenizer,
        placeholders,
        recycle_ids=selected_ids,
        script_mode="preserve" if no_translit else "latinize",
    )
    return result.tokenizer, len(selected_ids), removed_map
