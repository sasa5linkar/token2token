from __future__ import annotations

import runpy
from pathlib import Path

import pytest

from token2token import cli


@pytest.mark.parametrize(
    "subcommand",
    ["map", "adapt-tokenizer", "initialize-model", "evaluate"],
)
def test_subcommand_help_exits_successfully(subcommand, capsys):
    with pytest.raises(SystemExit) as caught:
        cli.main([subcommand, "--help"])

    assert caught.value.code == 0
    assert "usage:" in capsys.readouterr().out


def test_map_dispatches_to_token_mapping_by_default(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        cli.Token2token,
        "make",
        lambda **kwargs: calls.append(("token", kwargs)),
    )
    monkeypatch.setattr(
        cli.Word2word,
        "make",
        lambda **kwargs: calls.append(("word", kwargs)),
    )

    result = cli.main(
        [
            "map",
            "sr",
            "en",
            "--tokenizer1",
            "source-tokenizer",
            "--tokenizer2",
            "target-tokenizer",
            "--savedir",
            str(tmp_path),
        ]
    )

    assert result == 0
    assert len(calls) == 1
    kind, kwargs = calls[0]
    assert kind == "token"
    assert kwargs["lang1"] == "sr"
    assert kwargs["lang2"] == "en"
    assert kwargs["tokenizer1"] == "source-tokenizer"
    assert kwargs["tokenizer2"] == "target-tokenizer"


def test_map_word2word_flag_dispatches_to_word_mapping(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        cli.Token2token,
        "make",
        lambda **kwargs: calls.append(("token", kwargs)),
    )
    monkeypatch.setattr(
        cli.Word2word,
        "make",
        lambda **kwargs: calls.append(("word", kwargs)),
    )

    result = cli.main(["map", "sr", "en", "--word2word", "--savedir", str(tmp_path)])

    assert result == 0
    assert len(calls) == 1
    kind, kwargs = calls[0]
    assert kind == "word"
    assert kwargs["lang1"] == "sr"
    assert kwargs["lang2"] == "en"
    assert "tokenizer1" not in kwargs
    assert "tokenizer2" not in kwargs


def test_map_accepts_legacy_language_flags(monkeypatch):
    calls = []
    monkeypatch.setattr(cli.Token2token, "make", lambda **kwargs: calls.append(kwargs))

    assert cli.main(["map", "--lang1", "sr", "--lang2", "en"]) == 0
    assert calls[0]["lang1"] == "sr"
    assert calls[0]["lang2"] == "en"


def test_initialize_model_dispatches_modern_object_paths(monkeypatch, tmp_path):
    import token2token.weights as weights_module

    calls = []
    monkeypatch.setattr(
        weights_module,
        "reinitialize_weights",
        lambda **kwargs: calls.append(kwargs),
    )

    result = cli.main(
        [
            "initialize-model",
            "--model",
            "tiny-model",
            "--original-tokenizer",
            "old-tokenizer",
            "--extended-tokenizer",
            "new-tokenizer",
            "--output-dir",
            str(tmp_path),
            "--strategy",
            "length_weighted",
            "--no-verify-reload",
        ]
    )

    assert result == 0
    assert len(calls) == 1
    assert calls[0]["model"] == "tiny-model"
    assert calls[0]["original_tokenizer"] == "old-tokenizer"
    assert calls[0]["extended_tokenizer_path"] == "new-tokenizer"
    assert calls[0]["output_dir"] == str(tmp_path)
    assert calls[0]["initialization_strategy"] == "length_weighted"
    assert calls[0]["verify_reload"] is False


def test_evaluate_dispatches_baseline_and_markdown(monkeypatch, tmp_path):
    import transformers

    import token2token.evaluation as evaluation_module

    tokenizer_objects = {"current": object(), "baseline": object()}
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda name: tokenizer_objects[name],
    )
    monkeypatch.setattr(
        evaluation_module,
        "load_evaluation_texts",
        lambda path: [f"loaded:{path}"],
    )
    calls = []

    def fake_evaluate(tokenizer, texts, **kwargs):
        calls.append((tokenizer, texts, kwargs))
        return {"correctness": {}, "timing": {}}

    monkeypatch.setattr(evaluation_module, "evaluate_tokenizer", fake_evaluate)
    monkeypatch.setattr(
        evaluation_module,
        "render_evaluation_markdown",
        lambda result, title: f"# {title}\nrendered",
    )
    output = tmp_path / "report.md"

    result = cli.main(
        [
            "evaluate",
            "--tokenizer",
            "current",
            "--baseline",
            "baseline",
            "--input",
            "serbian.jsonl",
            "--output",
            str(output),
            "--format",
            "markdown",
            "--title",
            "Serbian",
            "--warmup",
            "0",
            "--repeats",
            "2",
        ]
    )

    assert result == 0
    assert calls == [
        (
            tokenizer_objects["current"],
            ["loaded:serbian.jsonl"],
            {
                "baseline": tokenizer_objects["baseline"],
                "warmup": 0,
                "repeats": 2,
            },
        )
    ]
    assert output.read_text(encoding="utf-8") == "# Serbian\nrendered\n"


@pytest.mark.parametrize(
    "script_name",
    ["make.py", "make_tokenizer.py", "transform_weights.py"],
)
def test_legacy_script_import_has_no_execution(monkeypatch, script_name):
    def fail_if_called(_argv=None):
        raise AssertionError("legacy script executed its command during import")

    monkeypatch.setattr(cli, "main", fail_if_called)
    root = Path(__file__).resolve().parents[1]

    namespace = runpy.run_path(str(root / script_name), run_name=f"import_{script_name}")

    assert callable(namespace["main"])
