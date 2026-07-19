from __future__ import annotations

from json import loads

import pytest
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace

from token2token.extend import adapt_tokenizer
from token2token.tokenizer_extension.composition import (
    CompositionPlan,
    build_composition_plan,
    serialize_composition_plans,
)


def old_tokenizer() -> Tokenizer:
    tokenizer = Tokenizer(
        BPE(vocab={"[UNK]": 0, "a": 1, "b": 2, "c": 3}, merges=[], unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = Whitespace()
    return tokenizer


def test_build_plan_records_old_constituents_and_lengths():
    plans = build_composition_plan(old_tokenizer(), {"ab": 4})

    assert plans == {
        4: CompositionPlan(
            token="ab",
            new_id=4,
            constituent_ids=(1, 2),
            constituent_tokens=("a", "b"),
            character_lengths=(1, 1),
            bilingual_candidates=(),
        )
    }


def test_bilingual_candidates_are_filtered_combined_and_normalized():
    mapping = {
        "ab": [
            (1, 2.0),
            (2, 1.0),
            (1, 1.0),
            (999, 20.0),
            (3, 0.0),
            ("missing", 4.0),
        ]
    }

    plan = build_composition_plan(
        old_tokenizer(),
        {"ab": 4},
        bilingual_mapping=mapping,
    )[4]

    assert [
        (candidate.target_id, candidate.target_token) for candidate in plan.bilingual_candidates
    ] == [
        (1, "a"),
        (2, "b"),
    ]
    assert [candidate.weight for candidate in plan.bilingual_candidates] == pytest.approx(
        [0.75, 0.25]
    )
    assert sum(candidate.weight for candidate in plan.bilingual_candidates) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("new_mapping", "message"),
    [
        ({"": 4}, "non-empty"),
        ({"zzz": 4}, "unknown-only"),
        ({"ab": 1}, "new-token ID"),
    ],
)
def test_invalid_constituent_plans_fail(new_mapping, message):
    with pytest.raises(ValueError, match=message):
        build_composition_plan(old_tokenizer(), new_mapping)


def test_special_constituents_are_rejected():
    tokenizer = old_tokenizer()
    tokenizer.add_special_tokens([AddedToken("<SPECIAL>", special=True)])

    with pytest.raises(ValueError, match="special"):
        build_composition_plan(tokenizer, {"<SPECIAL>": 20})


def test_duplicate_new_ids_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        build_composition_plan(old_tokenizer(), {"ab": 4, "ac": 4})


def test_plan_serialization_is_stable_and_auditable(tmp_path):
    plans = build_composition_plan(old_tokenizer(), {"ab": 4})
    output = tmp_path / "composition_plan.json"

    serialize_composition_plans(plans, output)

    payload = loads(output.read_text(encoding="utf-8"))
    assert payload["format_version"] == 1
    assert payload["plans"] == [plans[4].to_dict()]


def test_adaptation_workflow_embeds_and_saves_composition_plan(tmp_path):
    result = adapt_tokenizer(
        model=old_tokenizer(),
        dataset=["ab ab"],
        mode="append",
        extension_size=1,
        savedir=tmp_path,
        return_result=True,
    )

    assert result.composition_plan_path.is_file()
    payload = loads(result.composition_plan_path.read_text(encoding="utf-8"))
    new_id = result.new_vocab_map["ab"]
    assert payload["plans"][0]["new_id"] == new_id
    assert payload["plans"][0]["constituent_ids"] == [1, 2]
    manifest = loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["composition_plans"][str(new_id)]["token"] == "ab"
