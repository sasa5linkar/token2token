# Migration Guide

## Preserved Interfaces

- `Token2token.make(...)`
- `Token2token.load(...)`
- `Token2token(lang1, lang2)` and `Token2token(path=...)`
- callable mapping lookup
- unversioned mapping JSON
- `Word2word.make(...)`
- `make.py`, `make_tokenizer.py`, and `transform_weights.py`

## Behavior Changes

### Mapping Scores

Normalized CPE is now consistent between serial and multiprocessing code. Use
`score_mode="legacy_raw"` only when reproducing historical score magnitudes.

### Cutoff

`cutoff` selects the most frequent observed IDs rather than numerically low IDs.

### Direction

`Word2word.make("sr", "en")` remains `sr -> en`; language codes are no longer sorted.

### Reverse Files

Token mappings save only the requested direction unless `save_reverse=True`.
Word mappings retain reverse output by default for historical behavior.

### Tokenizer Adaptation

The default mode is `append`, the default script policy is `preserve`, and a corpus
plus `extension_size` is required. Recycling requires `recycle_ids` or an explicit
`prune_target`. There is no implicit Cyrillic/CJK pruning.

The default return remains:

```python
(extended_tokenizer_path, baseline_tokenizer_path, new_vocab_map_path)
```

Use `return_result=True` for manifests, objects, and composition-plan paths.

### Weight Transformation

Use `reinitialize_weights` with `original_tokenizer`, `new_tokenizer` or an
`AdaptationResult`, `initialization_strategy`, and `output_dir`. The old
`reinitialize_old=True` path was never complete and now raises an actionable error.

### CLI

Supported commands are:

```text
token2token map
token2token adapt-tokenizer
token2token initialize-model
token2token evaluate
```

Old scripts prepend the corresponding subcommand and have no import side effects.

## JSON

New mapping files include `format_version`, tokenizer identifiers, and metadata.
All fields required by old files remain accepted. Adaptation and embedding audit
files are separate and versioned.
