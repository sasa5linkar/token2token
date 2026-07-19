from __future__ import annotations

from token2token.tokenizer_extension.adaptation import adapt_tokenizer_workflow


def adapt_tokenizer(
    model,
    dataset=None,
    split: str = "train",
    prune_target: str | None = None,
    extension_size: int | None = None,
    no_translit: bool | None = None,
    savedir=None,
    n_lines: int | None = None,
    *,
    corpus=None,
    mode: str = "append",
    script_mode: str = "preserve",
    text_column: str = "text",
    recycle_ids=None,
    protected_ids=(),
    max_token_length: int | None = None,
    min_frequency: int = 1,
    batch_size: int = 1_000,
    return_result: bool = False,
    num_workers: int | None = None,
    **kwargs,
):
    """Adapt and save a tokenizer, retaining the historical path-tuple return."""
    if kwargs:
        unexpected = ", ".join(sorted(kwargs))
        raise TypeError(f"unexpected tokenizer adaptation arguments: {unexpected}")
    result = adapt_tokenizer_workflow(
        model,
        dataset=dataset,
        corpus=corpus,
        split=split,
        text_column=text_column,
        mode=mode,
        script_mode=script_mode,
        prune_target=prune_target,
        recycle_ids=recycle_ids,
        protected_ids=protected_ids,
        extension_size=extension_size,
        max_token_length=max_token_length,
        min_frequency=min_frequency,
        batch_size=batch_size,
        savedir=savedir,
        n_lines=n_lines,
        no_translit=no_translit,
        num_workers=num_workers,
    )
    if return_result:
        return result
    return (
        str(result.extended_tokenizer_path),
        str(result.baseline_tokenizer_path),
        str(result.vocab_map_path),
    )
