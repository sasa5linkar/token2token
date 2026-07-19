from __future__ import annotations

from json import loads

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from token2token.evaluation import (
    evaluate_embedding_initialization,
    evaluate_tokenizer,
    load_evaluation_texts,
    render_evaluation_markdown,
    save_evaluation_json,
)
from token2token.tokenizer_extension.composition import CompositionPlan

CYRILLIC_LJUBAV = "\u0459\u0443\u0431\u0430\u0432"


def word_tokenizer() -> Tokenizer:
    tokenizer = Tokenizer(
        WordLevel(
            vocab={"[UNK]": 0, "ljubav": 1, CYRILLIC_LJUBAV: 2, "je": 3},
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = Whitespace()
    return tokenizer


def test_tokenizer_metrics_are_exact_and_timing_is_separate():
    tokenizer = word_tokenizer()
    texts = ["ljubav je", f"{CYRILLIC_LJUBAV} je"]

    result = evaluate_tokenizer(
        tokenizer,
        texts,
        baseline=tokenizer,
        warmup=0,
        repeats=2,
    )

    correctness = result["correctness"]
    assert correctness == {
        "text_count": 2,
        "word_count": 4,
        "character_count": 15,
        "token_count": 4,
        "unknown_count": 0,
        "unique_token_count": 3,
        "vocabulary_size": 4,
        "fertility": 1.0,
        "characters_per_token": 3.75,
        "unknown_rate": 0.0,
        "round_trip_rate": 1.0,
        "vocabulary_usage_rate": 0.75,
        "baseline_tokenization_drift_rate": 0.0,
    }
    timing = result["timing"]
    assert timing["warmup"] == 0
    assert timing["repeats"] == 2
    assert timing["seconds"]["minimum"] <= timing["seconds"]["median"]
    assert timing["seconds"]["median"] <= timing["seconds"]["maximum"]
    assert timing["tokens_per_second_median"] > 0
    assert timing["texts_per_second_median"] > 0


def test_unknown_and_round_trip_rates_detect_failure():
    result = evaluate_tokenizer(word_tokenizer(), ["missing"], warmup=0, repeats=1)

    correctness = result["correctness"]
    assert correctness["unknown_count"] == 1
    assert correctness["unknown_rate"] == 1.0
    assert correctness["round_trip_rate"] == 0.0


@pytest.mark.parametrize(
    ("texts", "warmup", "repeats", "message"),
    [([], 0, 1, "at least one"), (["text"], -1, 1, "warmup"), (["text"], 0, 0, "repeats")],
)
def test_invalid_evaluation_inputs_fail(texts, warmup, repeats, message):
    with pytest.raises(ValueError, match=message):
        evaluate_tokenizer(word_tokenizer(), texts, warmup=warmup, repeats=repeats)


def test_jsonl_loader_returns_both_serbian_scripts():
    texts = load_evaluation_texts("tests/fixtures/serbian_eval.jsonl")

    assert len(texts) == 6
    assert "ljubav je" in texts
    assert f"{CYRILLIC_LJUBAV} \u0458\u0435" in texts


def test_json_and_markdown_renderers_separate_correctness_and_timing(tmp_path):
    result = evaluate_tokenizer(word_tokenizer(), ["ljubav je"], warmup=0, repeats=1)
    output = tmp_path / "evaluation.json"

    save_evaluation_json(result, output)
    markdown = render_evaluation_markdown(result, title="Serbian Test")

    assert loads(output.read_text(encoding="utf-8")) == result
    assert "# Serbian Test" in markdown
    assert "## Correctness" in markdown
    assert "## Timing" in markdown
    assert "linguistic quality" in markdown


def test_embedding_diagnostics_are_exact_and_labeled_structural():
    previous = torch.tensor([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [4.0, 4.0]])
    current = torch.cat((previous, torch.tensor([[1.0, 1.0]])))
    plan = CompositionPlan(
        token="ab",
        new_id=4,
        constituent_ids=(1, 2),
        constituent_tokens=("a", "b"),
        character_lengths=(1, 1),
        bilingual_candidates=(),
    )

    result = evaluate_embedding_initialization(
        previous,
        current,
        {4: plan},
        preserved_ids=(0, 1, 2, 3),
        strategy="constituent_mean",
        reload_verified=True,
        forward_verified=True,
    )

    assert result["evidence_type"] == "structural"
    assert result["linguistic_quality_claim"] is False
    assert result["preserved_row_max_error"] == 0.0
    assert result["new_rows"][0]["row_norm"] == pytest.approx(2**0.5)
    assert result["new_rows"][0]["cosine_to_constituent_mean"] == pytest.approx(1.0)
    assert result["reload_verified"] is True
    assert result["forward_verified"] is True
