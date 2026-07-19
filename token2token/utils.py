from __future__ import annotations

import platform
import warnings
from collections.abc import Iterable, Mapping
from itertools import islice
from json import dump, load, loads
from pathlib import Path

import requests
from datasets import load_dataset
from tokenizers.normalizers import Replace, Sequence
from transformers import AutoTokenizer

from token2token.corpora import build_aligned_dataset


def load_hf_tokenizer(name_or_tokenizer):
    if not isinstance(name_or_tokenizer, (str, Path)):
        return name_or_tokenizer
    return AutoTokenizer.from_pretrained(str(name_or_tokenizer))


def get_savedir(savedir=None):
    if savedir:
        destination = Path(savedir)
    elif platform.system() == "Windows":
        destination = Path("C:/word2word")
    else:
        destination = Path.home() / ".word2word"
    destination.mkdir(parents=True, exist_ok=True)
    return str(destination)


def exists(url):
    response = requests.head(url, timeout=30)
    return response.status_code == requests.codes.ok


def build_dataset(
    lang1,
    lang2,
    tokenizer1,
    tokenizer2,
    datapref=None,
    column1="src_text",
    column2="tgt_text",
    split="train",
    reverse=None,
    n_lines=None,
):
    """Compatibility wrapper for :func:`build_aligned_dataset`."""
    return build_aligned_dataset(
        lang1,
        lang2,
        tokenizer1,
        tokenizer2,
        datapref,
        column1=column1 or "src_text",
        column2=column2 or "tgt_text",
        split=split,
        reverse=reverse,
        n_lines=n_lines,
    )


def ds_iterator(
    identifier,
    split="train",
    streaming=True,
    limit=None,
    fn=None,
    text_column="text",
):
    """Yield text from a Hub dataset, dataset object, or ordinary iterable."""
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    dataset = (
        load_dataset(identifier, split=split, streaming=streaming)
        if isinstance(identifier, str)
        else identifier
    )
    rows = islice(iter(dataset), limit) if limit is not None else iter(dataset)
    for example in rows:
        if isinstance(example, str):
            text = example
        elif isinstance(example, Mapping):
            if text_column not in example:
                raise ValueError(f"dataset row is missing text column: {text_column}")
            text = example[text_column]
        else:
            raise TypeError("corpus must yield strings or mapping rows")
        if not isinstance(text, str):
            raise TypeError(f"dataset column {text_column!r} must contain strings")
        yield fn(text) if fn else text


def _backend_tokenizer(tokenizer):
    return getattr(tokenizer, "_tokenizer", tokenizer)


def get_vocab_and_merges(tokenizer) -> tuple[dict[str, int], list[tuple[str, str]]]:
    config = loads(_backend_tokenizer(tokenizer).to_str())
    model = config.get("model", {})
    if model.get("type") != "BPE":
        raise ValueError("tokenizer must use a BPE model")
    merges = []
    for value in model.get("merges") or []:
        if isinstance(value, list):
            merges.append(tuple(value))
        else:
            merges.append(tuple(value.split(" ", 1)))
    return dict(model["vocab"]), merges


def j_dump(obj, path):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as json_file:
        dump(obj, json_file, ensure_ascii=False, indent=2)


def j_read(path):
    with Path(path).open(encoding="utf-8") as json_file:
        return load(json_file)


CYRILLIC_TO_LATIN = {
    "\u0409": "Lj",
    "\u0459": "lj",
    "\u040a": "Nj",
    "\u045a": "nj",
    "\u040f": "D\u017e",
    "\u045f": "d\u017e",
    "\u0410": "A",
    "\u0430": "a",
    "\u0411": "B",
    "\u0431": "b",
    "\u0412": "V",
    "\u0432": "v",
    "\u0413": "G",
    "\u0433": "g",
    "\u0414": "D",
    "\u0434": "d",
    "\u0402": "\u0110",
    "\u0452": "\u0111",
    "\u0415": "E",
    "\u0435": "e",
    "\u0416": "\u017d",
    "\u0436": "\u017e",
    "\u0417": "Z",
    "\u0437": "z",
    "\u0418": "I",
    "\u0438": "i",
    "\u0408": "J",
    "\u0458": "j",
    "\u041a": "K",
    "\u043a": "k",
    "\u041b": "L",
    "\u043b": "l",
    "\u041c": "M",
    "\u043c": "m",
    "\u041d": "N",
    "\u043d": "n",
    "\u041e": "O",
    "\u043e": "o",
    "\u041f": "P",
    "\u043f": "p",
    "\u0420": "R",
    "\u0440": "r",
    "\u0421": "S",
    "\u0441": "s",
    "\u0422": "T",
    "\u0442": "t",
    "\u040b": "\u0106",
    "\u045b": "\u0107",
    "\u0423": "U",
    "\u0443": "u",
    "\u0424": "F",
    "\u0444": "f",
    "\u0425": "H",
    "\u0445": "h",
    "\u0426": "C",
    "\u0446": "c",
    "\u0427": "\u010c",
    "\u0447": "\u010d",
    "\u0428": "\u0160",
    "\u0448": "\u0161",
}

LATIN_DIGRAPHS_TO_CYRILLIC = (
    ("D\u017d", "\u040f"),
    ("D\u017e", "\u040f"),
    ("d\u017e", "\u045f"),
    ("LJ", "\u0409"),
    ("Lj", "\u0409"),
    ("lj", "\u0459"),
    ("NJ", "\u040a"),
    ("Nj", "\u040a"),
    ("nj", "\u045a"),
)
LATIN_TO_CYRILLIC = {
    latin: cyrillic for cyrillic, latin in CYRILLIC_TO_LATIN.items() if len(latin) == 1
}
SCRIPT_MODES = {"preserve", "latinize", "cyrillic"}


def _validate_script_mode(script_mode: str) -> None:
    if script_mode not in SCRIPT_MODES:
        choices = ", ".join(sorted(SCRIPT_MODES))
        raise ValueError(f"script_mode must be one of: {choices}")


def normalize_serbian_text(text: str, script_mode: str = "preserve") -> str:
    _validate_script_mode(script_mode)
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if script_mode == "preserve":
        return text
    if script_mode == "latinize":
        return text.translate(str.maketrans(CYRILLIC_TO_LATIN))

    normalized = text
    for latin, cyrillic in LATIN_DIGRAPHS_TO_CYRILLIC:
        normalized = normalized.replace(latin, cyrillic)
    return normalized.translate(str.maketrans(LATIN_TO_CYRILLIC))


def normalize_corpus(corpus: Iterable[str], script_mode: str = "preserve"):
    _validate_script_mode(script_mode)
    for text in corpus:
        yield normalize_serbian_text(text, script_mode)


def _script_replacements(script_mode: str) -> list[Replace]:
    if script_mode == "latinize":
        return [Replace(cyrillic, latin) for cyrillic, latin in CYRILLIC_TO_LATIN.items()]
    if script_mode == "cyrillic":
        pairs = [*LATIN_DIGRAPHS_TO_CYRILLIC, *LATIN_TO_CYRILLIC.items()]
        return [Replace(latin, cyrillic) for latin, cyrillic in pairs]
    return []


def add_serbian_normalizer(tokenizer, script_mode: str = "preserve"):
    """Apply the selected script policy to a raw or Hugging Face fast tokenizer."""
    _validate_script_mode(script_mode)
    if script_mode == "preserve":
        return tokenizer
    backend = _backend_tokenizer(tokenizer)
    normalizers = _script_replacements(script_mode)
    if backend.normalizer is not None:
        normalizers.append(backend.normalizer)
    backend.normalizer = Sequence(normalizers)
    return tokenizer


def add_translit_normalizer(tokenizer):
    return add_serbian_normalizer(tokenizer, "latinize")


def add_translit_normilizer(tokenizer):
    warnings.warn(
        "add_translit_normilizer is deprecated; use add_translit_normalizer",
        DeprecationWarning,
        stacklevel=2,
    )
    return add_translit_normalizer(tokenizer)
