from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from time import time
from typing import Any

from token2token.methods import (
    get_trans_pmi,
    get_vocab,
    most_frequent_ids,
    rerank,
    rerank_mp,
    update_dicts,
)
from token2token.token2token import Token2token
from token2token.utils import build_dataset, get_savedir


def adapt_word_tokenizer(tokenizer: Any) -> Callable[[str], list[str]]:
    """Return one strict callable for common word-tokenizer interfaces."""
    tokenize = getattr(tokenizer, "tokenize", None)
    morphs = getattr(tokenizer, "morphs", None)

    if callable(tokenize):
        tokenize_fn = tokenize
    elif callable(morphs):
        tokenize_fn = morphs
    elif callable(tokenizer):
        tokenize_fn = tokenizer
    else:
        raise TypeError("word tokenizer must provide .tokenize, .morphs, or a callable interface")

    def adapted(text: str) -> list[str]:
        tokens = tokenize_fn(text)
        if isinstance(tokens, (str, bytes)) or not isinstance(tokens, Iterable):
            raise TypeError("word tokenizer must return an iterable of token strings")
        result = list(tokens)
        if not all(isinstance(token, str) for token in result):
            raise TypeError("word tokenizer must return an iterable of token strings")
        return result

    return adapted


def _missing_word_dependency(language: str, package: str, error: Exception):
    message = (
        f"Word tokenization for {language!r} is unavailable. Install token2token[word] "
        f"to provide the optional {package} dependency."
    )
    raise ImportError(message) from error


def load_word_tokenizer(lang: str):
    """Load a language-aware tokenizer without importing optional packages eagerly."""
    try:
        if lang == "ko":
            from konlpy.tag import Mecab

            tokenizer, name = Mecab(), "konlpy-mecab"
        elif lang == "ja":
            import Mykytea

            kytea = Mykytea.Mykytea("-model jp-0.4.7-1.mod")
            tokenizer, name = kytea.getWS, "Mykytea-jp-0.4.7-1"
        elif lang == "zh_cn":
            import Mykytea

            kytea = Mykytea.Mykytea("-model ctb-0.4.0-1.mod")
            tokenizer, name = kytea.getWS, "Mykytea-ctb-0.4.0-1"
        elif lang == "zh_tw":
            import jieba

            tokenizer, name = jieba.lcut, "jieba"
        elif lang == "vi":
            from pyvi import ViTokenizer

            tokenizer, name = ViTokenizer, "pyvi"
        elif lang == "th":
            from pythainlp.tokenize import word_tokenize

            tokenizer, name = word_tokenize, "pythainlp"
        elif lang == "ar":
            import pyarabic.araby as araby

            tokenizer, name = araby.tokenize, "pyarabic"
        else:
            from nltk.tokenize import ToktokTokenizer

            tokenizer, name = ToktokTokenizer(), "nltk-toktok"
    except (ImportError, OSError) as error:
        packages = {
            "ko": "konlpy/Mecab",
            "ja": "Mykytea",
            "zh_cn": "Mykytea",
            "zh_tw": "jieba",
            "vi": "pyvi",
            "th": "pythainlp",
            "ar": "pyarabic",
        }
        _missing_word_dependency(lang, packages.get(lang, "nltk"), error)

    return adapt_word_tokenizer(tokenizer), name


def _word_tokenizer_name(tokenizer: Any) -> str:
    return getattr(tokenizer, "name_or_path", None) or type(tokenizer).__name__


class Word2word(Token2token):
    """A bilingual mapping between source- and target-language words."""

    @classmethod
    def make(
        cls,
        lang1: str,
        lang2: str,
        datapref=None,
        column1: str | None = None,
        column2: str | None = None,
        n_lines: int = 1_000_000,
        cutoff: int = 5_000,
        rerank_width: int = 100,
        rerank_impl: str = "multiprocessing",
        n_translations: int = 10,
        save_pmi: bool = False,
        savedir=None,
        num_workers: int = 8,
        *,
        split: str = "train",
        tokenizer1=None,
        tokenizer2=None,
        score_mode: str = "normalized",
        save_reverse: bool = True,
    ):
        """Build and save a word mapping from a sentence-aligned corpus."""
        if tokenizer1 is None:
            tokenizer1, tokenizer1_name = load_word_tokenizer(lang1)
        else:
            tokenizer1_name = _word_tokenizer_name(tokenizer1)
            tokenizer1 = adapt_word_tokenizer(tokenizer1)
        if tokenizer2 is None:
            tokenizer2, tokenizer2_name = load_word_tokenizer(lang2)
        else:
            tokenizer2_name = _word_tokenizer_name(tokenizer2)
            tokenizer2 = adapt_word_tokenizer(tokenizer2)

        dataset = build_dataset(
            lang1,
            lang2,
            tokenizer1,
            tokenizer2,
            datapref,
            column1,
            column2,
            split=split,
            n_lines=n_lines,
        )
        destination = Path(savedir or get_savedir())
        destination.mkdir(parents=True, exist_ok=True)

        word2x, x2word, x2cnt = get_vocab(dataset, lang1)
        word2y, y2word, y2cnt = get_vocab(dataset, lang2)
        collocate_ids1 = most_frequent_ids(x2cnt, cutoff)
        collocate_ids2 = most_frequent_ids(y2cnt, cutoff)
        x2xs, y2ys, x2ys, y2xs, sequence_lengths1, sequence_lengths2 = update_dicts(
            dataset,
            lang1,
            lang2,
            word2x,
            word2y,
            cutoff,
            n_lines,
            save_pmi,
            collocate_ids1=collocate_ids1,
            collocate_ids2=collocate_ids2,
        )

        def score(forward_counts, source_counts, collocate_counts):
            if rerank_impl == "simple":
                return rerank(
                    forward_counts,
                    source_counts,
                    collocate_counts,
                    rerank_width,
                    n_translations,
                    score_mode=score_mode,
                )
            if rerank_impl == "multiprocessing":
                return rerank_mp(
                    forward_counts,
                    source_counts,
                    collocate_counts,
                    rerank_width,
                    n_translations,
                    num_workers,
                    score_mode=score_mode,
                )
            raise ValueError("rerank_impl must be 'simple' or 'multiprocessing'")

        started = time()
        x2ys_cpe = score(x2ys, x2cnt, x2xs)
        y2xs_cpe = score(y2xs, y2cnt, y2ys)
        metadata = {
            "algorithm": "cpe",
            "mapping_level": "word",
            "score_mode": score_mode,
            "n_sentences": len(dataset) if hasattr(dataset, "__len__") else n_lines,
            "cutoff": cutoff,
            "rerank_width": rerank_width,
            "n_translations": n_translations,
            "elapsed_seconds": time() - started,
            "dataset": datapref if isinstance(datapref, str) else type(datapref).__name__,
            "split": split,
            "column1": column1 or "src_text",
            "column2": column2 or "tgt_text",
        }
        cls.save(
            lang1,
            lang2,
            destination,
            word2x,
            word2y,
            x2word,
            x2ys_cpe,
            y2word,
            y2xs=y2xs_cpe,
            t1name=tokenizer1_name,
            t2name=tokenizer2_name,
            metadata=metadata,
            save_reverse=save_reverse,
        )

        if save_pmi:
            n_x = sum(sequence_lengths1)
            n_y = sum(sequence_lengths2)
            n_xy = sum(
                left * right
                for left, right in zip(sequence_lengths1, sequence_lengths2, strict=True)
            )
            x2ys_pmi = get_trans_pmi(
                x2ys, x2cnt, y2cnt, n_xy, n_x, n_y, rerank_width, n_translations
            )
            y2xs_pmi = get_trans_pmi(
                y2xs, y2cnt, x2cnt, n_xy, n_y, n_x, rerank_width, n_translations
            )
            cls.save(
                lang1,
                lang2,
                destination / "pmi",
                word2x,
                word2y,
                x2word,
                x2ys_pmi,
                y2word,
                y2xs=y2xs_pmi,
                t1name=tokenizer1_name,
                t2name=tokenizer2_name,
                metadata=dict(metadata, algorithm="pmi", score_mode="pmi"),
                save_reverse=True,
            )

        mapping = cls(lang1, lang2, word2x, word2y, x2word, y2word, x2ys_cpe)
        mapping.metadata = metadata
        mapping.reverse_mapping = cls(
            lang2,
            lang1,
            word2y,
            word2x,
            y2word,
            x2word,
            y2xs_cpe,
        )
        mapping.reverse_mapping.metadata = dict(metadata, reversed_from=f"{lang1}-{lang2}")
        return mapping
