import platform
from json import dump, load, loads
from os import makedirs
from os import path as px

import requests
from datasets import load_dataset
from tokenizers.normalizers import Replace, Sequence
from transformers import AutoTokenizer

from token2token.corpora import build_aligned_dataset


def load_hf_tokenizer(name):
    return AutoTokenizer.from_pretrained(name)


def get_savedir(savedir=None):
    if savedir:
        makedirs(savedir, exist_ok=True)
        return savedir

    if platform.system() == "Windows":
        savedir = "C:/word2word"
    else:
        savedir = px.join(px.expanduser("~"), ".word2word")

    if not px.exists(savedir):
        makedirs(savedir, exist_ok=True)
    return savedir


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


def ds_iterator(identifier, split="train", streaming=True, limit=None, fn=None):
    dataset = load_dataset(identifier, split=split, streaming=streaming)
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        dataset = dataset.take(limit)
    for example in dataset:
        text = example["text"]
        yield fn(text) if fn else text


def get_vocab_and_merges(tokenizer) -> tuple[dict[str, int], list[tuple[str, str]]]:
    config = loads(tokenizer._tokenizer.to_str())
    merges = [
        tuple(value) if isinstance(value, list) else tuple(value.split(" "))
        for value in config["model"]["merges"]
    ]
    return config["model"]["vocab"], merges


def j_dump(obj, path):
    with open(path, "w", encoding="utf-8") as json_file:
        dump(obj, json_file, ensure_ascii=False)


def j_read(path):
    with open(path, encoding="utf-8") as json_file:
        return load(json_file)


cyrillic_to_latin = {
    "Љ": "Lj",
    "љ": "lj",
    "Њ": "Nj",
    "њ": "nj",
    "Џ": "Dž",
    "џ": "dž",
    "А": "A",
    "а": "a",
    "Б": "B",
    "б": "b",
    "В": "V",
    "в": "v",
    "Г": "G",
    "г": "g",
    "Д": "D",
    "д": "d",
    "Ђ": "Đ",
    "ђ": "đ",
    "Е": "E",
    "е": "e",
    "Ж": "Ž",
    "ж": "ž",
    "З": "Z",
    "з": "z",
    "И": "I",
    "и": "i",
    "Ј": "J",
    "ј": "j",
    "К": "K",
    "к": "k",
    "Л": "L",
    "л": "l",
    "М": "M",
    "м": "m",
    "Н": "N",
    "н": "n",
    "О": "O",
    "о": "o",
    "П": "P",
    "п": "p",
    "Р": "R",
    "р": "r",
    "С": "S",
    "с": "s",
    "Т": "T",
    "т": "t",
    "Ћ": "Ć",
    "ћ": "ć",
    "У": "U",
    "у": "u",
    "Ф": "F",
    "ф": "f",
    "Х": "H",
    "х": "h",
    "Ц": "C",
    "ц": "c",
    "Ч": "Č",
    "ч": "č",
    "Ш": "Š",
    "ш": "š",
}


def add_translit_normilizer(tokenizer):
    translit_normalizers = [
        Replace(cyrillic, latin) for cyrillic, latin in cyrillic_to_latin.items()
    ]
    existing_normalizer = tokenizer.normalizer
    if existing_normalizer is not None:
        tokenizer.normalizer = Sequence([Sequence(translit_normalizers), existing_normalizer])
    else:
        tokenizer.normalizer = Sequence(translit_normalizers)
    return tokenizer
