import json
from pathlib import Path

import pytest
from datasets import Dataset

from token2token import Token2token

FIXTURES = Path(__file__).parent / "fixtures"


class FixedTokenizer:
    def __init__(self, name, vocab):
        self.name_or_path = name
        self._vocab = vocab

    def tokenize(self, text):
        return text.split()

    def get_vocab(self):
        return dict(self._vocab)


def test_legacy_mapping_loads_through_constructor_and_alias():
    path = FIXTURES / "legacy-en-fr.json"

    direct = Token2token(path=path)
    alias = Token2token.load(path)

    assert direct("apple") == {"pomme": 0.5}
    assert alias("apple") == direct("apple")
    assert alias("pear") == {}
    assert alias.x2token == {1: "apple", 2: "pear"}
    assert alias.compute_summary() == {
        "n_valid_tokens": 2,
        "n_valid_targets": 1,
        "n_total_tokens": 2,
        "n_total_targets": 2,
        "n_translations_per_token": 0.5,
        "n_sentences": None,
    }


def test_load_alias_accepts_language_pair_and_savedir(tmp_path):
    path = tmp_path / "en-fr.json"
    path.write_text((FIXTURES / "legacy-en-fr.json").read_text(encoding="utf-8"), encoding="utf-8")

    mapping = Token2token.load("en", "fr", savedir=tmp_path)

    assert mapping("apple") == {"pomme": 0.5}


def test_summary_handles_empty_mapping():
    mapping = Token2token(
        "en",
        "fr",
        {"apple": 1},
        {"pomme": 10},
        {1: "apple"},
        {10: "pomme"},
        {},
    )

    assert mapping.compute_summary()["n_translations_per_token"] == 0.0


def test_save_supports_legacy_reverse_positional_arguments(tmp_path):
    Token2token.save(
        "en",
        "fr",
        tmp_path,
        {"apple": 1},
        {"pomme": 10},
        {1: "apple"},
        {1: [(10, 0.5)]},
        {10: "pomme"},
        {10: [(1, 0.4)]},
        "source-tokenizer",
        "target-tokenizer",
    )

    forward = json.loads((tmp_path / "en-fr.json").read_text(encoding="utf-8"))
    reverse = json.loads((tmp_path / "fr-en.json").read_text(encoding="utf-8"))
    assert forward["format_version"] == 1
    assert forward["src_tokenizer"] == "source-tokenizer"
    assert forward["translations"]["apple"] == [{"pomme": 0.5}]
    assert reverse["src_tokenizer"] == "target-tokenizer"
    assert reverse["translations"]["pomme"] == [{"apple": 0.4}]


def test_make_saves_valid_cpe_and_pmi_mappings(tmp_path):
    dataset = Dataset.from_dict(
        {
            "src_text": ["apple red", "apple sweet"],
            "tgt_text": ["pomme rouge", "pomme douce"],
        }
    )
    source = FixedTokenizer("source-tokenizer", {"apple": 100, "red": 2, "sweet": 7})
    target = FixedTokenizer("target-tokenizer", {"pomme": 9000, "rouge": 3, "douce": 8})

    mapping = Token2token.make(
        "en",
        "fr",
        source,
        target,
        datapref=dataset,
        column1="src_text",
        column2="tgt_text",
        n_lines=2,
        cutoff=2,
        rerank_impl="simple",
        n_translations=3,
        save_pmi=True,
        save_reverse=True,
        savedir=tmp_path,
        num_workers=1,
    )

    assert mapping.lang1 == "en"
    assert (tmp_path / "en-fr.json").is_file()
    assert (tmp_path / "fr-en.json").is_file()
    assert (tmp_path / "pmi" / "en-fr.json").is_file()
    assert (tmp_path / "pmi" / "fr-en.json").is_file()
    for path in tmp_path.rglob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["format_version"] == 1
        assert payload["translations"]


def test_unknown_source_token_has_actionable_error():
    mapping = Token2token.load(FIXTURES / "legacy-en-fr.json")

    with pytest.raises(KeyError, match="query token 'banana' not found"):
        mapping("banana")
