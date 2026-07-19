from __future__ import annotations

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel

from token2token.tokenizer_extension.adaptation import append_tokens, recycle_tokens
from token2token.tokenizer_extension.composition import (
    BilingualCandidate,
    CompositionPlan,
    build_composition_plan,
)
from token2token.tokenizer_extension.models import (
    EmbeddingAudit,
    initialize_embedding_row,
    modify_embeddings,
)


def formula_plan(**overrides) -> CompositionPlan:
    values = {
        "token": "ab",
        "new_id": 4,
        "constituent_ids": (1, 2),
        "constituent_tokens": ("a", "b"),
        "character_lengths": (1, 3),
        "bilingual_candidates": (
            BilingualCandidate(2, "b", 0.25),
            BilingualCandidate(3, "c", 0.75),
        ),
    }
    values.update(overrides)
    return CompositionPlan(**values)


@pytest.fixture
def previous_weights():
    return torch.tensor([[0.0, 0.0], [2.0, 4.0], [4.0, 8.0], [10.0, 20.0]])


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [
        ("global_mean", [4.0, 8.0]),
        ("constituent_mean", [3.0, 6.0]),
        ("length_weighted", [3.5, 7.0]),
        ("mapping_weighted", [8.5, 17.0]),
    ],
)
def test_initialization_formulas_are_exact(previous_weights, strategy, expected):
    result = initialize_embedding_row(previous_weights, formula_plan(), strategy)

    assert torch.equal(result, torch.tensor(expected))
    assert result.requires_grad is False


def test_seeded_random_initialization_is_exact_and_repeatable(previous_weights):
    generator = torch.Generator().manual_seed(17)
    expected = torch.randn(2, generator=generator) * 0.05 + 0.1

    first = initialize_embedding_row(
        previous_weights,
        formula_plan(),
        "random",
        random_seed=17,
        random_mean=0.1,
        random_std=0.05,
    )
    second = initialize_embedding_row(
        previous_weights,
        formula_plan(),
        "random",
        random_seed=17,
        random_mean=0.1,
        random_std=0.05,
    )

    assert torch.equal(first, expected)
    assert torch.equal(second, expected)


@pytest.mark.parametrize(
    ("strategy", "plan", "message"),
    [
        (
            "constituent_mean",
            formula_plan(constituent_ids=(), constituent_tokens=(), character_lengths=()),
            "constituent",
        ),
        (
            "constituent_mean",
            formula_plan(
                constituent_ids=(99,), constituent_tokens=("bad",), character_lengths=(1,)
            ),
            "outside",
        ),
        (
            "length_weighted",
            formula_plan(character_lengths=(0, 0)),
            "positive",
        ),
        (
            "mapping_weighted",
            formula_plan(bilingual_candidates=(BilingualCandidate(2, "b", 0.0),)),
            "positive",
        ),
        (
            "mapping_weighted",
            formula_plan(bilingual_candidates=(BilingualCandidate(99, "bad", 1.0),)),
            "outside",
        ),
    ],
)
def test_invalid_formula_inputs_fail(previous_weights, strategy, plan, message):
    with pytest.raises(ValueError, match=message):
        initialize_embedding_row(previous_weights, plan, strategy)


def small_tokenizer() -> Tokenizer:
    tokenizer = Tokenizer(
        BPE(vocab={"[UNK]": 0, "a": 1, "b": 2, "x": 3}, merges=[], unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = Whitespace()
    return tokenizer


def tiny_model(*, tied: bool) -> GPT2LMHeadModel:
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=4,
            n_embd=4,
            n_layer=1,
            n_head=1,
            n_positions=16,
            n_ctx=16,
            bos_token_id=None,
            eos_token_id=None,
            tie_word_embeddings=tied,
        )
    )
    with torch.no_grad():
        model.get_input_embeddings().weight.copy_(
            torch.arange(16, dtype=torch.float32).reshape(4, 4)
        )
        if not tied:
            model.get_output_embeddings().weight.copy_(
                torch.arange(100, 116, dtype=torch.float32).reshape(4, 4)
            )
    return model


def test_append_resizes_preserves_rows_and_keeps_tied_weights():
    old_tokenizer = small_tokenizer()
    adaptation = append_tokens(
        old_tokenizer,
        ["ab"],
        new_merges=[("a", "b")],
    )
    plans = build_composition_plan(old_tokenizer, adaptation.new_vocab_map)
    model = tiny_model(tied=True)
    previous = model.get_input_embeddings().weight.detach().clone()

    audit = modify_embeddings(
        model,
        old_tokenizer,
        adaptation.tokenizer,
        composition_plans=plans,
        strategy="constituent_mean",
    )

    current = model.get_input_embeddings().weight.detach()
    assert isinstance(audit, EmbeddingAudit)
    assert audit.mode == "append"
    assert current.shape == (5, 4)
    assert torch.equal(current[:4], previous)
    assert torch.equal(current[4], previous[[1, 2]].mean(dim=0))
    assert (
        model.get_input_embeddings().weight.data_ptr()
        == model.get_output_embeddings().weight.data_ptr()
    )
    assert [operation.token_id for operation in audit.operations] == [4]
    assert audit.preserved_input_max_error == 0.0


def test_recycle_does_not_resize_and_only_changes_requested_row():
    old_tokenizer = small_tokenizer()
    adaptation = recycle_tokens(old_tokenizer, ["ab"], recycle_ids=[3])
    plans = build_composition_plan(old_tokenizer, adaptation.new_vocab_map)
    model = tiny_model(tied=True)
    embedding_module = model.get_input_embeddings()
    previous = embedding_module.weight.detach().clone()

    audit = modify_embeddings(
        model,
        old_tokenizer,
        adaptation.tokenizer,
        composition_plans=plans,
        strategy="constituent_mean",
    )

    current = model.get_input_embeddings().weight.detach()
    assert audit.mode == "recycle"
    assert model.get_input_embeddings() is embedding_module
    assert current.shape == previous.shape
    assert torch.equal(current[:3], previous[:3])
    assert torch.equal(current[3], previous[[1, 2]].mean(dim=0))
    assert audit.removed_tokens == {"x": 3}
    assert [operation.token_id for operation in audit.operations] == [3]


def test_untied_output_rows_and_bias_are_initialized_consistently():
    old_tokenizer = small_tokenizer()
    adaptation = append_tokens(old_tokenizer, ["ab"], new_merges=[("a", "b")])
    plans = build_composition_plan(old_tokenizer, adaptation.new_vocab_map)
    model = tiny_model(tied=False)
    model.get_output_embeddings().bias = torch.nn.Parameter(torch.tensor([10.0, 20.0, 40.0, 80.0]))
    previous_input = model.get_input_embeddings().weight.detach().clone()
    previous_output = model.get_output_embeddings().weight.detach().clone()
    previous_bias = model.get_output_embeddings().bias.detach().clone()

    audit = modify_embeddings(
        model,
        old_tokenizer,
        adaptation.tokenizer,
        composition_plans=plans,
        strategy="length_weighted",
    )

    input_embedding = model.get_input_embeddings()
    output_embedding = model.get_output_embeddings()
    expected_input = (previous_input[1] + previous_input[2]) / 2
    expected_output = (previous_output[1] + previous_output[2]) / 2
    expected_bias = (previous_bias[1] + previous_bias[2]) / 2
    assert torch.equal(input_embedding.weight[:4], previous_input)
    assert torch.equal(output_embedding.weight[:4], previous_output)
    assert torch.equal(output_embedding.bias[:4], previous_bias)
    assert torch.equal(input_embedding.weight[4], expected_input)
    assert torch.equal(output_embedding.weight[4], expected_output)
    assert torch.equal(output_embedding.bias[4], expected_bias)
    assert input_embedding.weight.data_ptr() != output_embedding.weight.data_ptr()
    assert [operation.token_id for operation in audit.operations] == [4]
    assert audit.preserved_output_max_error == 0.0
    assert audit.preserved_bias_max_error == 0.0


def test_legacy_strategy_alias_is_supported():
    old_tokenizer = small_tokenizer()
    adaptation = append_tokens(old_tokenizer, ["ab"])
    model = tiny_model(tied=True)

    audit = modify_embeddings(
        model,
        old_tokenizer,
        adaptation.tokenizer,
        init_method="mean_of_constituents",
    )

    assert audit.strategy == "constituent_mean"
