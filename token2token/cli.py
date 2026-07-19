from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from token2token.token2token import Token2token
from token2token.word2word import Word2word


def _add_language_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("source_language", nargs="?", help="source ISO language code")
    parser.add_argument("target_language", nargs="?", help="target ISO language code")
    parser.add_argument("--lang1", dest="source_language_option", help=argparse.SUPPRESS)
    parser.add_argument("--lang2", dest="target_language_option", help=argparse.SUPPRESS)


def _language_pair(args, parser: argparse.ArgumentParser) -> tuple[str, str]:
    lang1 = args.source_language_option or args.source_language
    lang2 = args.target_language_option or args.target_language
    if not lang1 or not lang2:
        parser.error("map requires source and target language codes")
    return lang1, lang2


def _run_map(args, parser: argparse.ArgumentParser) -> int:
    lang1, lang2 = _language_pair(args, parser)
    common = {
        "lang1": lang1,
        "lang2": lang2,
        "datapref": args.dataset,
        "column1": args.column1,
        "column2": args.column2,
        "split": args.split,
        "n_lines": args.n_lines,
        "cutoff": args.cutoff,
        "rerank_width": args.rerank_width,
        "rerank_impl": args.rerank_impl,
        "n_translations": args.n_translations,
        "save_pmi": args.save_pmi,
        "savedir": args.savedir,
        "num_workers": args.num_workers,
        "score_mode": args.score_mode,
        "save_reverse": args.save_reverse,
    }
    if args.word2word:
        Word2word.make(**common)
    else:
        Token2token.make(
            **common,
            tokenizer1=args.tokenizer1,
            tokenizer2=args.tokenizer2,
        )
    return 0


def _run_adapt(args, _parser: argparse.ArgumentParser) -> int:
    from token2token.extend import adapt_tokenizer

    adapt_tokenizer(
        model=args.model,
        dataset=args.dataset,
        split=args.split,
        text_column=args.text_column,
        mode=args.mode,
        script_mode=args.script_mode,
        prune_target=args.prune_target,
        extension_size=args.extension_size,
        no_translit=args.no_translit,
        savedir=args.savedir,
        n_lines=args.n_lines,
        min_frequency=args.min_frequency,
        max_token_length=args.max_token_length,
        num_workers=args.num_workers,
    )
    return 0


def _run_initialize(args, _parser: argparse.ArgumentParser) -> int:
    from token2token.weights import reinitialize_weights

    reinitialize_weights(
        lang1=args.lang1,
        lang2=args.lang2,
        model=args.model,
        extended_tokenizer_path=args.extended_tokenizer,
        pruned_tokenizer_path=args.pruned_tokenizer,
        new_vocab_map_path=args.new_vocab_map,
        original_tokenizer=args.original_tokenizer,
        composition_plans=args.composition_plans,
        initialization_strategy=args.strategy,
        output_dir=args.output_dir,
        mapping=args.mapping,
        datapref=args.dataset,
        split=args.split,
        column1=args.column1,
        column2=args.column2,
        n_lines=args.n_lines,
        reinitialize_old=args.reinitialize_old,
        no_overlap=args.no_overlap,
        num_workers=args.num_workers,
        savedir=args.savedir,
        sample_text=args.sample_text,
        verify_reload=not args.no_verify_reload,
        random_seed=args.random_seed,
    )
    return 0


def _run_evaluate(args, _parser: argparse.ArgumentParser) -> int:
    from transformers import AutoTokenizer

    from token2token.evaluation import (
        evaluate_tokenizer,
        load_evaluation_texts,
        render_evaluation_markdown,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    baseline = AutoTokenizer.from_pretrained(args.baseline) if args.baseline else None
    texts = load_evaluation_texts(args.input)
    result = evaluate_tokenizer(
        tokenizer,
        texts,
        baseline=baseline,
        warmup=args.warmup,
        repeats=args.repeats,
    )
    if args.format == "markdown":
        rendered = render_evaluation_markdown(result, title=args.title)
    else:
        rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="token2token",
        description="Build bilingual mappings and adapt tokenizers and models.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    map_parser = subparsers.add_parser("map", help="build a bilingual token or word mapping")
    _add_language_arguments(map_parser)
    map_parser.add_argument("--tokenizer1", default="openai-community/gpt2")
    map_parser.add_argument("--tokenizer2", default="openai-community/gpt2")
    map_parser.add_argument("--dataset", "--datapref", dest="dataset")
    map_parser.add_argument("--column1", default="src_text")
    map_parser.add_argument("--column2", default="tgt_text")
    map_parser.add_argument("--split", default="train")
    map_parser.add_argument("--word2word", action="store_true")
    map_parser.add_argument("--n-lines", "--n_lines", dest="n_lines", type=int, default=1_000_000)
    map_parser.add_argument("--cutoff", type=int, default=5_000)
    map_parser.add_argument(
        "--rerank-width", "--rerank_width", dest="rerank_width", type=int, default=100
    )
    map_parser.add_argument(
        "--rerank-impl",
        "--rerank_impl",
        dest="rerank_impl",
        choices=("simple", "multiprocessing"),
        default="multiprocessing",
    )
    map_parser.add_argument(
        "--n-translations", "--n_translations", dest="n_translations", type=int, default=10
    )
    map_parser.add_argument("--save-pmi", "--save_pmi", dest="save_pmi", action="store_true")
    map_parser.add_argument("--save-reverse", action="store_true")
    map_parser.add_argument(
        "--score-mode",
        choices=("normalized", "legacy_raw"),
        default="normalized",
    )
    map_parser.add_argument("--savedir")
    map_parser.add_argument(
        "--num-workers", "--num_workers", dest="num_workers", type=int, default=8
    )
    map_parser.set_defaults(handler=_run_map)

    adapt_parser = subparsers.add_parser("adapt-tokenizer", help="adapt a BPE tokenizer")
    adapt_parser.add_argument("--model", required=True)
    adapt_parser.add_argument("--dataset")
    adapt_parser.add_argument("--split", default="train")
    adapt_parser.add_argument("--text-column", default="text")
    adapt_parser.add_argument("--mode", choices=("append", "recycle"), default="append")
    adapt_parser.add_argument(
        "--script-mode",
        choices=("preserve", "latinize", "cyrillic"),
        default="preserve",
    )
    adapt_parser.add_argument("--prune-target", "--prune_target", dest="prune_target")
    adapt_parser.add_argument(
        "--extension-size", "--extension_size", dest="extension_size", type=int
    )
    adapt_parser.add_argument(
        "--no-translit",
        "--no_translit",
        dest="no_translit",
        action="store_true",
        default=None,
    )
    adapt_parser.add_argument("--min-frequency", type=int, default=1)
    adapt_parser.add_argument("--max-token-length", type=int)
    adapt_parser.add_argument("--n-lines", "--n_lines", dest="n_lines", type=int)
    adapt_parser.add_argument("--savedir")
    adapt_parser.add_argument(
        "--num-workers", "--num_workers", dest="num_workers", type=int, default=8
    )
    adapt_parser.set_defaults(handler=_run_adapt)

    init_parser = subparsers.add_parser(
        "initialize-model", help="initialize model rows for an adapted tokenizer"
    )
    init_parser.add_argument("--lang1")
    init_parser.add_argument("--lang2")
    init_parser.add_argument("--model", required=True)
    init_parser.add_argument("--original-tokenizer")
    init_parser.add_argument("--extended-tokenizer")
    init_parser.add_argument("--pruned-tokenizer")
    init_parser.add_argument("--new-vocab-map")
    init_parser.add_argument("--composition-plans")
    init_parser.add_argument("--mapping")
    init_parser.add_argument("--dataset", "--datapref", dest="dataset")
    init_parser.add_argument("--split", default="train")
    init_parser.add_argument("--column1", default="src_text")
    init_parser.add_argument("--column2", default="tgt_text")
    init_parser.add_argument("--n-lines", type=int)
    init_parser.add_argument(
        "--strategy",
        choices=(
            "random",
            "global_mean",
            "constituent_mean",
            "length_weighted",
            "mapping_weighted",
        ),
        default="constituent_mean",
    )
    init_parser.add_argument("--reinitialize-old", action="store_true")
    init_parser.add_argument("--no-overlap", default="en")
    init_parser.add_argument("--num-workers", type=int, default=8)
    init_parser.add_argument("--savedir")
    init_parser.add_argument("--output-dir")
    init_parser.add_argument("--sample-text")
    init_parser.add_argument("--random-seed", type=int, default=0)
    init_parser.add_argument("--no-verify-reload", action="store_true")
    init_parser.set_defaults(handler=_run_initialize)

    evaluate_parser = subparsers.add_parser("evaluate", help="evaluate a tokenizer")
    evaluate_parser.add_argument("--tokenizer", required=True)
    evaluate_parser.add_argument("--baseline")
    evaluate_parser.add_argument("--input", required=True)
    evaluate_parser.add_argument("--output")
    evaluate_parser.add_argument("--format", choices=("json", "markdown"), default="json")
    evaluate_parser.add_argument("--title", default="Tokenizer Evaluation")
    evaluate_parser.add_argument("--warmup", type=int, default=1)
    evaluate_parser.add_argument("--repeats", type=int, default=3)
    evaluate_parser.set_defaults(handler=_run_evaluate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.handler(args, parser)


if __name__ == "__main__":
    raise SystemExit(main())
