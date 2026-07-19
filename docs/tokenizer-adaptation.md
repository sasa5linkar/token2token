# Tokenizer Adaptation

## Modes

### Append

Append adds new BPE vocabulary entries at new numeric IDs. Every existing token ID
must remain unchanged. A language model must resize its input embeddings and, where
applicable, its output head and bias.

### Recycle

Recycle replaces only caller-selected model-vocabulary IDs and keeps the embedding
matrix size fixed. Special IDs and `protected_ids` cannot be selected. Existing
merges that refer to removed tokens are discarded.

Recycle is appropriate only when the caller has independent evidence that selected
tokens are expendable. The library does not infer token utility.

## Continued BPE Training

`train_continued_bpe` tokenizes corpus words with the complete tokenizer backend,
counts adjacent token pairs, and repeatedly merges the highest-frequency valid pair.

The trainer:

- represents each segmentation as a token tuple;
- breaks equal-frequency ties lexically;
- rejects tokens already present in the base or generated vocabulary;
- enforces `min_frequency` and `max_token_length`;
- stops safely when the heap is empty;
- reports requested/produced sizes and the exhaustion reason.

## Serbian Script Policy

- `preserve`: keep both Latin and Cyrillic input unchanged. This is the default.
- `latinize`: transliterate Serbian Cyrillic to Serbian Latin.
- `cyrillic`: transliterate Serbian Latin to Cyrillic.

The selected normalizer is installed before corpus encoding and retained in the saved
tokenizer, so training and runtime input follow the same policy. No Cyrillic, CJK, or
other script is pruned unless `recycle` receives explicit IDs or `prune_target`.

## Safety Invariants

Each adaptation verifies:

1. the tokenizer model is BPE;
2. all original IDs remain unchanged in append mode;
3. only assigned IDs change in recycle mode;
4. special and protected IDs retain their tokens;
5. token IDs are unique;
6. resulting vocabulary size matches the selected mode;
7. new merge operands and products exist in the resulting vocabulary.

## Outputs

`adapt_tokenizer(..., return_result=True)` returns `AdaptationResult` and saves:

- `my-pruned-tokenizer/`: the normalized pre-adaptation baseline (historical name);
- `my-tokenizer/`: the adapted tokenizer;
- `my-tokenizer/new_vocab_map.json`;
- `my-tokenizer/adaptation_manifest.json`;
- `my-tokenizer/composition_plan.json`.

The manifest records assignments, replaced tokens, added merges, script policy,
protected IDs, training termination, and invariant outcomes.

## Example

```python
from token2token import adapt_tokenizer

result = adapt_tokenizer(
    model="your/model",
    dataset="your/serbian-corpus",
    text_column="text",
    mode="append",
    script_mode="preserve",
    extension_size=2_000,
    min_frequency=2,
    max_token_length=32,
    savedir="outputs/adaptation",
    return_result=True,
)
```

## Limits

Vocabulary compression does not by itself improve a model. New rows are initially
untrained, and changed segmentation alters positions and attention. Evaluate on held-
out text, continue language-model training, and then test downstream tasks.
