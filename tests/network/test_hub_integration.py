from __future__ import annotations

import json
from pathlib import Path

import pytest
from transformers import AutoModelForCausalLM, AutoTokenizer

from token2token.evaluation import evaluate_tokenizer, load_evaluation_texts
from token2token.tokenizer_extension.adaptation import append_tokens
from token2token.tokenizer_extension.composition import build_composition_plan
from token2token.weights import reinitialize_weights


@pytest.mark.network
def test_tiny_public_causal_model_transforms_and_reloads(tmp_path):
    model_id = "hf-internal-testing/tiny-random-gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id)
    candidate = "novareczaembeddingtest"
    assert candidate not in tokenizer.get_vocab()
    adaptation = append_tokens(tokenizer, [candidate])
    plans = build_composition_plan(tokenizer, adaptation.new_vocab_map)

    result = reinitialize_weights(
        model=model,
        original_tokenizer=tokenizer,
        new_tokenizer=adaptation.tokenizer,
        composition_plans=plans,
        output_dir=tmp_path / "tiny-model",
        sample_text="test",
    )

    assert result.reload_verified is True
    assert result.forward_verified is True


@pytest.mark.network
def test_qwen35_tokenizer_serbian_measurement(tmp_path):
    tokenizer_id = "Qwen/Qwen3.5-0.8B"
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    fixture = Path(__file__).parents[1] / "fixtures" / "serbian_eval.jsonl"
    texts = load_evaluation_texts(fixture)

    result = evaluate_tokenizer(tokenizer, texts, warmup=1, repeats=3)
    output = tmp_path / "qwen35_serbian_tokenizer.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    assert result["correctness"]["text_count"] == 6
    assert result["correctness"]["token_count"] > 0
    assert result["correctness"]["unknown_rate"] == 0.0
    assert output.is_file()
