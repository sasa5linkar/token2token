from __future__ import annotations

import builtins

import pytest
from datasets import Dataset

from token2token.word2word import (
    Word2word,
    adapt_word_tokenizer,
    load_word_tokenizer,
)


class TokenizeObject:
    def tokenize(self, text):
        return (part.upper() for part in text.split())


class MorphObject:
    def morphs(self, text):
        return tuple(text.split("-"))


@pytest.mark.parametrize(
    ("tokenizer", "text", "expected"),
    [
        (TokenizeObject(), "one two", ["ONE", "TWO"]),
        (lambda text: text.split("/"), "one/two", ["one", "two"]),
        (MorphObject(), "one-two", ["one", "two"]),
    ],
)
def test_adapt_word_tokenizer_supports_common_interfaces(tokenizer, text, expected):
    adapted = adapt_word_tokenizer(tokenizer)

    result = adapted(text)

    assert result == expected
    assert isinstance(result, list)


def test_adapt_word_tokenizer_rejects_non_string_results():
    adapted = adapt_word_tokenizer(lambda _text: [1, 2])

    with pytest.raises(TypeError, match="token strings"):
        adapted("ignored")


def test_missing_optional_tokenizer_names_install_extra(monkeypatch):
    real_import = builtins.__import__

    def missing_pyvi(name, *args, **kwargs):
        if name == "pyvi" or name.startswith("pyvi."):
            raise ModuleNotFoundError("No module named 'pyvi'", name="pyvi")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_pyvi)

    with pytest.raises(ImportError, match=r"token2token\[word\].*pyvi"):
        load_word_tokenizer("vi")


def test_word2word_make_retains_direction_and_builds_reverse_mapping(tmp_path):
    corpus = Dataset.from_dict(
        {
            "src_text": ["zeta alpha", "zeta"],
            "tgt_text": ["jedan dva", "jedan"],
        }
    )

    mapping = Word2word.make(
        "zz",
        "aa",
        datapref=corpus,
        n_lines=2,
        cutoff=0,
        rerank_width=10,
        rerank_impl="simple",
        n_translations=2,
        savedir=tmp_path,
        tokenizer1=str.split,
        tokenizer2=str.split,
        save_reverse=True,
    )

    assert mapping.lang1 == "zz"
    assert mapping.lang2 == "aa"
    assert set(mapping.token2x) == {"zeta", "alpha"}
    assert set(mapping.token2y) == {"jedan", "dva"}
    assert mapping("zeta")["jedan"] == pytest.approx(1.0)
    assert mapping.reverse_mapping.lang1 == "aa"
    assert mapping.reverse_mapping("jedan")["zeta"] == pytest.approx(1.0)
    assert (tmp_path / "zz-aa.json").is_file()
    assert (tmp_path / "aa-zz.json").is_file()
