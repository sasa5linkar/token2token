from __future__ import annotations

from json import loads

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GPT2Config,
    GPT2LMHeadModel,
    PreTrainedTokenizerFast,
)

import token2token
from token2token.tokenizer_extension.adaptation import append_tokens
from token2token.tokenizer_extension.composition import build_composition_plan
from token2token.weights import TransformationResult, reinitialize_weights


def fast_tokenizer():
    backend = Tokenizer(
        BPE(vocab={"[UNK]": 0, "a": 1, "b": 2, "x": 3}, merges=[], unk_token="[UNK]")
    )
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")


def tiny_model():
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=4,
            n_embd=8,
            n_layer=1,
            n_head=1,
            n_positions=16,
            n_ctx=16,
            bos_token_id=None,
            eos_token_id=None,
            tie_word_embeddings=True,
        )
    )
    with torch.no_grad():
        model.get_input_embeddings().weight.copy_(
            torch.arange(32, dtype=torch.float32).reshape(4, 8)
        )
    return model


def test_transformation_saves_reloads_and_runs_forward(tmp_path):
    original_tokenizer = fast_tokenizer()
    adaptation = append_tokens(
        original_tokenizer,
        ["ab"],
        new_merges=[("a", "b")],
    )
    plans = build_composition_plan(original_tokenizer, adaptation.new_vocab_map)
    output_dir = tmp_path / "transformed"

    result = reinitialize_weights(
        model=tiny_model(),
        original_tokenizer=original_tokenizer,
        new_tokenizer=adaptation.tokenizer,
        composition_plans=plans,
        initialization_strategy="constituent_mean",
        output_dir=output_dir,
        sample_text="ab",
    )

    assert isinstance(result, TransformationResult)
    assert result.reload_verified is True
    assert result.forward_verified is True
    assert result.embedding_audit.resulting_vocab_size == 5
    assert result.embedding_audit_path.is_file()
    assert result.transformation_manifest_path.is_file()
    assert (output_dir / "config.json").is_file()
    assert (output_dir / "tokenizer.json").is_file()

    reloaded_tokenizer = AutoTokenizer.from_pretrained(output_dir)
    reloaded_model = AutoModelForCausalLM.from_pretrained(output_dir)
    encoded = reloaded_tokenizer("ab", return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        output = reloaded_model(**encoded)
    assert reloaded_tokenizer.convert_tokens_to_ids("ab") == 4
    assert output.logits.shape == (1, 1, 5)
    assert output.logits.requires_grad is False

    audit = loads(result.embedding_audit_path.read_text(encoding="utf-8"))
    manifest = loads(result.transformation_manifest_path.read_text(encoding="utf-8"))
    assert audit["operations"][0]["token"] == "ab"
    assert manifest["reload_verified"] is True
    assert manifest["forward_verified"] is True


def test_transformation_accepts_adaptation_result(tmp_path):
    original_tokenizer = fast_tokenizer()
    adaptation = append_tokens(original_tokenizer, ["ab"])

    result = reinitialize_weights(
        model=tiny_model(),
        original_tokenizer=original_tokenizer,
        adaptation=adaptation,
        output_dir=tmp_path / "adaptation-result",
        verify_reload=False,
    )

    assert result.reload_verified is False
    assert result.forward_verified is False
    assert result.tokenizer.convert_tokens_to_ids("ab") == 4


def test_precomputed_mapping_weighted_plan_needs_no_corpus_rebuild(tmp_path):
    original_tokenizer = fast_tokenizer()
    adaptation = append_tokens(original_tokenizer, ["ab"])
    plans = build_composition_plan(
        original_tokenizer,
        adaptation.new_vocab_map,
        bilingual_mapping={"ab": [(1, 1.0), (2, 3.0)]},
    )

    result = reinitialize_weights(
        model=tiny_model(),
        original_tokenizer=original_tokenizer,
        new_tokenizer=adaptation.tokenizer,
        composition_plans=plans,
        initialization_strategy="mapping_weighted",
        output_dir=tmp_path / "mapping-weighted",
        verify_reload=False,
    )

    payload = loads(result.composition_plan_path.read_text(encoding="utf-8"))
    candidates = payload["plans"][0]["bilingual_candidates"]
    assert [candidate["target_id"] for candidate in candidates] == [1, 2]
    assert [candidate["weight"] for candidate in candidates] == pytest.approx([0.25, 0.75])


def test_transformation_requires_original_and_new_tokenizers(tmp_path):
    with pytest.raises(ValueError, match="original tokenizer"):
        reinitialize_weights(
            model=tiny_model(),
            new_tokenizer=fast_tokenizer(),
            output_dir=tmp_path,
        )
    with pytest.raises(ValueError, match="adapted tokenizer"):
        reinitialize_weights(
            model=tiny_model(),
            original_tokenizer=fast_tokenizer(),
            output_dir=tmp_path,
        )


def test_public_package_exports_transformation_api():
    assert token2token.reinitialize_weights is reinitialize_weights
    assert token2token.TransformationResult is TransformationResult
