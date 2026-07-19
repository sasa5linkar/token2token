from __future__ import annotations

from collections.abc import Callable, Iterable
from itertools import islice
from typing import Any

from datasets import Dataset, load_dataset

DEFAULT_DATASET = "Helsinki-NLP/OpenSubtitles2024"


def tokenize_text(tokenizer: Any, text: str) -> list[str]:
    """Tokenize text through a Hugging Face, callable, or morphology interface."""
    if callable(getattr(tokenizer, "tokenize", None)):
        tokens = tokenizer.tokenize(text)
    elif callable(tokenizer):
        tokens = tokenizer(text)
    elif callable(getattr(tokenizer, "morphs", None)):
        tokens = tokenizer.morphs(text)
    else:
        raise TypeError(
            "tokenizer does not provide a supported tokenization interface "
            "(.tokenize, callable, or .morphs)"
        )

    if isinstance(tokens, (str, bytes)) or not isinstance(tokens, Iterable):
        raise TypeError("tokenizer must return an iterable of token strings")
    result = list(tokens)
    if not all(isinstance(token, str) for token in result):
        raise TypeError("tokenizer must return an iterable of token strings")
    return result


def _validate_columns(dataset: Any, column1: str, column2: str) -> None:
    columns = getattr(dataset, "column_names", None)
    if isinstance(columns, dict):
        columns = next(iter(columns.values()), [])
    if columns is None:
        return
    missing = [column for column in (column1, column2) if column not in columns]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"dataset is missing required text column(s): {joined}")


def _limit_dataset(dataset: Any, n_lines: int | None):
    if n_lines is None:
        return dataset
    if n_lines <= 0:
        raise ValueError("n_lines must be positive")
    if isinstance(dataset, Dataset):
        return dataset.select(range(min(n_lines, len(dataset))))
    take = getattr(dataset, "take", None)
    if callable(take):
        return take(n_lines)
    return Dataset.from_list(list(islice(iter(dataset), n_lines)))


def _validate_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} text must be a non-empty string")
    return value


def build_aligned_dataset(
    lang1: str,
    lang2: str,
    tokenizer1: Any,
    tokenizer2: Any,
    source: Any = None,
    *,
    column1: str = "src_text",
    column2: str = "tgt_text",
    split: str = "train",
    reverse: bool | None = None,
    n_lines: int | None = None,
    streaming: bool = True,
    load_fn: Callable[..., Any] = load_dataset,
):
    """Load and tokenize a sentence-aligned bilingual dataset."""
    if not isinstance(lang1, str) or not lang1:
        raise ValueError("lang1 must be a non-empty string")
    if not isinstance(lang2, str) or not lang2:
        raise ValueError("lang2 must be a non-empty string")
    if lang1 == lang2:
        raise ValueError("lang1 and lang2 must be different")
    if n_lines is not None and n_lines <= 0:
        raise ValueError("n_lines must be positive")

    column1 = column1 or "src_text"
    column2 = column2 or "tgt_text"

    if source is None:
        dataset_lang1, dataset_lang2 = sorted((lang1, lang2))
        if reverse is None:
            reverse = dataset_lang1 != lang1
        dataset = load_fn(
            DEFAULT_DATASET,
            split=split,
            data_files=(
                f"dev/{dataset_lang1}-{dataset_lang2}/"
                f"{dataset_lang1}-{dataset_lang2}.parquet"
            ),
            streaming=streaming,
        )
    elif isinstance(source, str):
        if reverse is None:
            reverse = False
        dataset = load_fn(source, split=split, streaming=streaming)
    else:
        if reverse is None:
            reverse = False
        dataset = source

    _validate_columns(dataset, column1, column2)
    dataset = _limit_dataset(dataset, n_lines)

    def preprocess(example: dict[str, Any]) -> dict[str, list[str]]:
        first_column, second_column = (column2, column1) if reverse else (column1, column2)
        source_text = _validate_text(example[first_column], "source")
        target_text = _validate_text(example[second_column], "target")
        return {
            lang1: tokenize_text(tokenizer1, source_text),
            lang2: tokenize_text(tokenizer2, target_text),
        }

    map_fn = getattr(dataset, "map", None)
    if not callable(map_fn):
        raise TypeError("dataset source must provide a callable .map method")
    return map_fn(preprocess)
