from __future__ import annotations

from json import loads
from pathlib import Path

import pytest
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import BPE, WordLevel
from tokenizers.pre_tokenizers import Whitespace

from token2token.extend import adapt_tokenizer
from token2token.tokenizer_extension.adaptation import (
    AdaptationResult,
    append_tokens,
    clone_tokenizer,
    recycle_tokens,
)
from token2token.utils import (
    add_serbian_normalizer,
    normalize_corpus,
    normalize_serbian_text,
)

CYRILLIC_LJUBAV = "\u0459\u0443\u0431\u0430\u0432"
CYRILLIC_TOKEN = "\u0459"
CHINESE_TOKEN = "\u4e2d"


def bpe_tokenizer(*, shuffled: bool = False) -> Tokenizer:
    vocab_items = [
        ("[UNK]", 0),
        ("a", 1),
        ("b", 2),
        ("x", 3),
        (CYRILLIC_TOKEN, 4),
        (CHINESE_TOKEN, 5),
        ("l", 6),
        ("j", 7),
        ("u", 8),
        ("v", 9),
    ]
    if shuffled:
        vocab_items = [vocab_items[index] for index in (3, 0, 8, 2, 5, 1, 9, 4, 7, 6)]
    tokenizer = Tokenizer(BPE(vocab=dict(vocab_items), merges=[], unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    return tokenizer


def test_append_preserves_old_ids_and_adds_valid_merge():
    tokenizer = bpe_tokenizer()
    old_vocab = tokenizer.get_vocab()

    result = append_tokens(tokenizer, ["ab"], new_merges=[("a", "b")])

    new_vocab = result.tokenizer.get_vocab()
    assert all(new_vocab[token] == token_id for token, token_id in old_vocab.items())
    assert new_vocab["ab"] == len(old_vocab)
    assert result.tokenizer.encode("ab").tokens == ["ab"]
    assert result.manifest.mode == "append"
    assert result.manifest.invariant_results["unchanged_ids_preserved"] is True


def test_recycle_uses_stored_numeric_id_not_json_insertion_order():
    tokenizer = bpe_tokenizer(shuffled=True)
    old_vocab = tokenizer.get_vocab()

    result = recycle_tokens(
        tokenizer,
        ["ab"],
        recycle_ids=[3],
        new_merges=[("a", "b")],
    )

    new_vocab = result.tokenizer.get_vocab()
    assert "x" not in new_vocab
    assert new_vocab["ab"] == 3
    assert new_vocab["a"] == old_vocab["a"]
    assert new_vocab["b"] == old_vocab["b"]
    assert result.manifest.assignments[0].previous_token == "x"


def test_special_and_configured_ids_cannot_be_recycled():
    tokenizer = bpe_tokenizer()
    special_id = tokenizer.add_special_tokens([AddedToken("<SPECIAL>", special=True)])
    assert special_id == 1
    actual_special_id = tokenizer.token_to_id("<SPECIAL>")

    with pytest.raises(ValueError, match="special or protected"):
        recycle_tokens(tokenizer, ["new"], recycle_ids=[actual_special_id])
    with pytest.raises(ValueError, match="special or protected"):
        recycle_tokens(tokenizer, ["new"], recycle_ids=[3], protected_ids=[3])


@pytest.mark.parametrize("new_tokens", [["ab", "ab"], ["a"]])
def test_duplicate_or_existing_new_tokens_fail(new_tokens):
    with pytest.raises(ValueError, match="duplicate|already exists"):
        append_tokens(bpe_tokenizer(), new_tokens)


def test_none_merges_are_accepted_and_old_merges_survive():
    tokenizer = bpe_tokenizer()

    appended = append_tokens(tokenizer, ["ab"], new_merges=None)
    recycled = recycle_tokens(tokenizer, ["new"], recycle_ids=[3], new_merges=None)

    assert appended.tokenizer.token_to_id("ab") is not None
    assert recycled.tokenizer.token_to_id("new") == 3


def test_non_bpe_tokenizer_fails_clearly():
    tokenizer = Tokenizer(WordLevel(vocab={"[UNK]": 0, "a": 1}, unk_token="[UNK]"))

    with pytest.raises(ValueError, match="BPE"):
        append_tokens(tokenizer, ["ab"])


def test_recycle_does_not_implicitly_remove_cyrillic_or_chinese_tokens():
    tokenizer = bpe_tokenizer()

    result = recycle_tokens(tokenizer, ["ab"], recycle_ids=[3])

    assert result.tokenizer.token_to_id(CYRILLIC_TOKEN) == 4
    assert result.tokenizer.token_to_id(CHINESE_TOKEN) == 5
    assert result.manifest.removed_tokens == ("x",)


def test_serbian_preserve_and_latinize_policies_apply_consistently():
    assert normalize_serbian_text("ljubav", "preserve") == "ljubav"
    assert normalize_serbian_text(CYRILLIC_LJUBAV, "preserve") == CYRILLIC_LJUBAV
    assert normalize_serbian_text(CYRILLIC_LJUBAV, "latinize") == "ljubav"
    assert list(normalize_corpus([CYRILLIC_LJUBAV], "latinize")) == ["ljubav"]

    tokenizer = add_serbian_normalizer(clone_tokenizer(bpe_tokenizer()), "latinize")
    assert tokenizer.normalizer.normalize_str(CYRILLIC_LJUBAV) == "ljubav"
    assert tokenizer.encode(CYRILLIC_LJUBAV).tokens == tokenizer.encode("ljubav").tokens


def test_unknown_script_policy_fails_clearly():
    with pytest.raises(ValueError, match="script_mode"):
        normalize_serbian_text("tekst", "automatic")


def test_adapt_tokenizer_saves_reloadable_outputs_and_manifest(tmp_path):
    result = adapt_tokenizer(
        model=bpe_tokenizer(),
        dataset=["ab ab"],
        mode="append",
        script_mode="preserve",
        extension_size=1,
        savedir=tmp_path,
        return_result=True,
    )

    assert isinstance(result, AdaptationResult)
    assert result.extended_tokenizer_path.is_dir()
    assert result.baseline_tokenizer_path.is_dir()
    assert result.vocab_map_path.is_file()
    assert result.manifest_path.is_file()
    reloaded = Tokenizer.from_file(str(result.extended_tokenizer_path / "tokenizer.json"))
    assert reloaded.token_to_id("ab") is not None
    manifest = loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["mode"] == "append"
    assert manifest["training"]["produced_size"] == 1


def test_recycle_workflow_saves_and_reloads_without_resizing(tmp_path):
    original = bpe_tokenizer(shuffled=True)
    original_size = len(original.get_vocab())

    result = adapt_tokenizer(
        model=original,
        dataset=["ab ab"],
        mode="recycle",
        recycle_ids=[3],
        extension_size=1,
        savedir=tmp_path,
        return_result=True,
    )

    reloaded = Tokenizer.from_file(str(result.extended_tokenizer_path / "tokenizer.json"))
    assert len(reloaded.get_vocab()) == original_size
    assert reloaded.token_to_id("ab") == 3
    assert reloaded.token_to_id("x") is None
    assert reloaded.encode("ab").tokens == ["ab"]
    assert result.manifest.mode == "recycle"


def test_adapt_tokenizer_legacy_return_paths_exist(tmp_path):
    paths = adapt_tokenizer(
        model=bpe_tokenizer(),
        dataset=["ab"],
        mode="append",
        extension_size=1,
        savedir=tmp_path,
    )

    assert len(paths) == 3
    assert all(Path(path).exists() for path in paths)


def test_adapt_tokenizer_requires_a_corpus_instead_of_returning_fake_paths(tmp_path):
    with pytest.raises(ValueError, match="dataset or corpus"):
        adapt_tokenizer(model=bpe_tokenizer(), savedir=tmp_path)


def test_manifest_round_trip_preserves_assignment_details():
    result = recycle_tokens(bpe_tokenizer(), ["ab"], recycle_ids=[3])

    payload = result.manifest.to_dict()

    assert payload["assignments"] == [
        {"token": "ab", "token_id": 3, "previous_token": "x", "mode": "recycle"}
    ]
    assert payload["original_vocab_size"] == payload["resulting_vocab_size"]
