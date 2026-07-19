import pytest
from datasets import Dataset


class WhitespaceTokenizer:
    def tokenize(self, text):
        return text.split()


def parallel_dataset():
    return Dataset.from_dict(
        {
            "src_text": ["hello world", "good day"],
            "tgt_text": ["zdravo svete", "dobar dan"],
        }
    )


def test_build_aligned_dataset_tokenizes_custom_dataset():
    from token2token.corpora import build_aligned_dataset

    result = build_aligned_dataset(
        "en",
        "sr",
        WhitespaceTokenizer(),
        WhitespaceTokenizer(),
        parallel_dataset(),
    )

    rows = list(result)
    assert [row["en"] for row in rows] == [["hello", "world"], ["good", "day"]]
    assert [row["sr"] for row in rows] == [["zdravo", "svete"], ["dobar", "dan"]]


def test_build_aligned_dataset_reverses_every_row():
    from token2token.corpora import build_aligned_dataset

    result = build_aligned_dataset(
        "sr",
        "en",
        WhitespaceTokenizer(),
        WhitespaceTokenizer(),
        parallel_dataset(),
        reverse=True,
    )

    rows = list(result)
    assert [row["sr"] for row in rows] == [["zdravo", "svete"], ["dobar", "dan"]]
    assert [row["en"] for row in rows] == [["hello", "world"], ["good", "day"]]


def test_build_aligned_dataset_applies_limit_once():
    from token2token.corpora import build_aligned_dataset

    result = build_aligned_dataset(
        "en",
        "sr",
        WhitespaceTokenizer(),
        WhitespaceTokenizer(),
        parallel_dataset(),
        n_lines=1,
    )

    assert len(result) == 1
    assert result[0]["en"] == ["hello", "world"]


def test_build_aligned_dataset_rejects_missing_column():
    from token2token.corpora import build_aligned_dataset

    dataset = Dataset.from_dict({"src_text": ["hello"]})

    with pytest.raises(ValueError, match="missing required text column.*tgt_text"):
        build_aligned_dataset(
            "en",
            "sr",
            WhitespaceTokenizer(),
            WhitespaceTokenizer(),
            dataset,
        )


def test_build_aligned_dataset_rejects_blank_text():
    from token2token.corpora import build_aligned_dataset

    dataset = Dataset.from_dict({"src_text": [""], "tgt_text": ["zdravo"]})

    with pytest.raises(ValueError, match="source text must be a non-empty string"):
        build_aligned_dataset(
            "en",
            "sr",
            WhitespaceTokenizer(),
            WhitespaceTokenizer(),
            dataset,
        )


@pytest.mark.parametrize("n_lines", [0, -1])
def test_build_aligned_dataset_rejects_nonpositive_limit(n_lines):
    from token2token.corpora import build_aligned_dataset

    with pytest.raises(ValueError, match="n_lines must be positive"):
        build_aligned_dataset(
            "en",
            "sr",
            WhitespaceTokenizer(),
            WhitespaceTokenizer(),
            parallel_dataset(),
            n_lines=n_lines,
        )


def test_tokenize_text_accepts_callable_and_morphs_interfaces():
    from token2token.corpora import tokenize_text

    class MorphTokenizer:
        def morphs(self, text):
            return text.split("-")

    assert tokenize_text(lambda text: text.split(), "a b") == ["a", "b"]
    assert tokenize_text(MorphTokenizer(), "a-b") == ["a", "b"]


def test_tokenize_text_rejects_invalid_results():
    from token2token.corpora import tokenize_text

    with pytest.raises(TypeError, match="must return an iterable of token strings"):
        tokenize_text(lambda text: text, "abc")

    with pytest.raises(TypeError, match="does not provide a supported tokenization interface"):
        tokenize_text(object(), "abc")
