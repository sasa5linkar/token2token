# token2token

`token2token` builds bilingual token or word mappings from sentence-aligned corpora,
extends BPE tokenizers, and initializes model rows for newly added or recycled tokens.

This fork preserves the original mapping interfaces while repairing dataset reversal,
CPE scoring, serialization, command-line behavior, BPE extension, tokenizer ID safety,
and model transformation. See [the audit](docs/audit.md) for exact changes.

## Install

Python 3.10-3.12 is supported.

```bash
python -m venv .venv
python -m pip install -e ".[dev]" -c constraints.txt
```

Optional language-specific word tokenizers are installed with:

```bash
python -m pip install -e ".[word]" -c constraints.txt
```

## Build A Token Mapping

```python
from token2token import Token2token

mapping = Token2token.make(
    lang1="sr",
    lang2="en",
    tokenizer1="Qwen/Qwen3.5-0.8B",
    tokenizer2="Qwen/Qwen3.5-0.8B",
    datapref="your/parallel-dataset",
    column1="src_text",
    column2="tgt_text",
    n_lines=100_000,
    savedir="outputs/mappings",
)
print(mapping("ljubav"))
```

The CLI equivalent is:

```bash
token2token map sr en \
  --tokenizer1 Qwen/Qwen3.5-0.8B \
  --tokenizer2 Qwen/Qwen3.5-0.8B \
  --dataset your/parallel-dataset \
  --column1 src_text --column2 tgt_text \
  --savedir outputs/mappings
```

Scores are association scores, not probabilities. Normalized CPE is the default;
`score_mode="legacy_raw"` retains the historical scale.

Existing JSON files remain loadable:

```python
from token2token import Token2token

mapping = Token2token.load("outputs/mappings/sr-en.json")
```

## Build A Word Mapping

```python
from token2token import Word2word

mapping = Word2word.make(
    "sr",
    "en",
    datapref="your/parallel-dataset",
    column1="src_text",
    column2="tgt_text",
    savedir="outputs/words",
)
```

Use `token2token map sr en --word2word ...` from the CLI. Optional tokenizer
packages are imported only for the requested language.

## Adapt A BPE Tokenizer

Append mode grows the vocabulary and requires model resizing:

```python
from token2token import adapt_tokenizer

result = adapt_tokenizer(
    model="Qwen/Qwen3.5-0.8B",
    dataset="your/serbian-text-dataset",
    mode="append",
    script_mode="preserve",
    extension_size=1_000,
    savedir="outputs/serbian-tokenizer",
    return_result=True,
)
```

Recycle mode keeps the vocabulary size fixed and replaces only explicit IDs:

```python
result = adapt_tokenizer(
    model="your/model",
    dataset="your/serbian-text-dataset",
    mode="recycle",
    recycle_ids=[100, 101, 102],
    extension_size=3,
    savedir="outputs/recycled-tokenizer",
    return_result=True,
)
```

No script is pruned implicitly. `script_mode` is `preserve`, `latinize`, or
`cyrillic`; the same normalizer is used during extension training and runtime.
Every run saves an adaptation manifest, vocabulary map, and constituent plan.

See [tokenizer adaptation](docs/tokenizer-adaptation.md) for invariants and caveats.

## Initialize And Save A Model

```python
from token2token import reinitialize_weights

transformed = reinitialize_weights(
    model="your/model",
    original_tokenizer="your/model",
    adaptation=result,
    initialization_strategy="constituent_mean",
    output_dir="outputs/serbian-model",
)
```

Available strategies are `random`, `global_mean`, `constituent_mean`,
`length_weighted`, and `mapping_weighted`. The output is saved, reloaded through
Transformers Auto classes, and checked with a no-gradient forward pass by default.

Compositional rows are initialization heuristics. Continued language-model training
is required. See [embedding initialization](docs/embedding-initialization.md).

## Evaluate

```bash
token2token evaluate \
  --tokenizer Qwen/Qwen3.5-0.8B \
  --input tests/fixtures/serbian_eval.jsonl \
  --output outputs/qwen-serbian.json
```

The evaluator reports correctness metrics separately from timing. Measured results
and limitations are in [the evaluation report](docs/evaluation-report.md).

## Verification

```bash
python -m ruff check .
python -m ruff format --check .
python -m compileall -q token2token tests
python -m pytest -m "not network"
python -m build
python -m pip check
```

Hub checks are opt-in:

```bash
python -m pytest tests/network/test_hub_integration.py -m network -v
```

## Research Basis

The word-mapping method derives from:

```bibtex
@inproceedings{choe2020word2word,
  author = {Yo Joong Choe and Kyubyong Park and Dongwoo Kim},
  title = {word2word: A Collection of Bilingual Lexicons for 3,564 Language Pairs},
  booktitle = {Proceedings of LREC 2020},
  year = {2020}
}
```

Maintainer of the token-level extension: Mihailo Skoric. Rehabilitation fork:
[`sasa5linkar/token2token`](https://github.com/sasa5linkar/token2token).
