# Token2token Rehabilitation Design

## Status

Approved for implementation on 2026-07-19.

## Objective

Rehabilitate `procesaur/token2token` as a tested, compatibility-preserving
library for bilingual token mapping, BPE tokenizer adaptation, and model
embedding initialization. The fork must retain existing mapping APIs and JSON
files while providing corrected, explicit behavior for new workflows.

## Repository And Environment

- Fork: `sasa5linkar/token2token`
- Upstream: `procesaur/token2token`
- Local checkout: `C:\Users\sasa5\source\repos\token2token`
- Implementation branch: `repair/v1.1`
- Python: 3.12 in a repository-local `.venv`
- Hugging Face cache: `C:\Users\sasa5\.cache\huggingface`

The checkout, Git metadata, environment, caches, datasets, and generated model
artifacts remain outside OneDrive. Final human-readable reports may be copied
to the AI-news project separately.

## Compatibility Contract

The following interfaces remain supported:

- `Token2token.make(...)`
- `Token2token(lang1, lang2)` and `Token2token(path=...)`
- Callable lookup through `mapping(token, n_best=...)`
- Existing unversioned mapping JSON files
- `Word2word.make(...)` and legacy loading behavior
- Existing top-level scripts as compatibility entry points

Corrected files add schema and algorithm metadata without making those fields
mandatory when old mappings are loaded. Legacy raw CPE scores remain available
through an explicit compatibility mode; corrected APIs use normalized CPE.

## Architecture

### Packaging And Environment

Move authoritative project metadata to `pyproject.toml`, declare all mandatory
runtime dependencies, and separate optional word-tokenizer and development
dependencies. Add a reproducible constraints file, clean-install smoke test,
Ruff configuration, pytest configuration, and CI for supported Python versions.

### Dataset Layer

The dataset adapter accepts Hugging Face dataset identifiers or dataset-like
objects. It validates columns, handles language reversal with a closure or
`fn_kwargs`, applies deterministic row limits, and permits offline synthetic
fixtures. Network access must never be required by unit tests.

### Mapping Layer

The mapping implementation preserves the controlled-predictive-effect method
while making its semantics explicit:

1. Tokenize sentence-aligned source and target examples.
2. Count token occurrences and sentence-level cross-language associations.
3. Build source-side collocate corrections from frequency-ranked tokens.
4. Limit raw target candidates by `rerank_width`.
5. Calculate canonical normalized CPE scores.
6. Produce numerically equivalent single-process and multiprocessing results.
7. Save forward mappings and an optional reverse mapping in JSON.

Scores are association measurements, not probabilities. The output records
the algorithm, score mode, tokenizer identifiers, corpus identifier, columns,
row limit, and creation format version.

### Tokenizer Adaptation Layer

Tokenizer adaptation supports two explicit modes:

- `append`: add BPE tokens and resize model embeddings.
- `recycle`: replace selected low-value vocabulary IDs without changing size.

The implementation validates that a tokenizer is BPE-based. It identifies
entries using stored numeric IDs rather than JSON object position, protects
special and configured high-frequency tokens, rejects duplicate token strings,
checks merge validity, and terminates cleanly when no valid pair remains.

Every adaptation emits a manifest containing original and resulting vocabulary
sizes, preserved tokens, removed tokens, added tokens, ID assignments, merges,
normalization mode, training corpus metadata, and invariant results.

Serbian script handling is explicit:

- `preserve` retains Serbian Latin and Cyrillic input and is the default.
- `latinize` normalizes Cyrillic before extension training and inference.
- `cyrillic` is reserved for an explicit Cyrillic-normalized workflow.

Normalization must be applied consistently before both tokenizer training and
runtime encoding.

### Compositional Tokens And Embeddings

The extension trainer may collapse an old token sequence into one frequent new
token. Before modifying the tokenizer, the original tokenizer records the full
constituent token IDs for each proposed token. New embedding rows support:

- random initialization;
- global old-vocabulary mean;
- arithmetic mean of constituent embeddings;
- constituent-length-weighted mean;
- bilingual mapping-weighted mean where validated mappings exist.

Unchanged rows are copied exactly. Recycled rows are overwritten intentionally.
Append mode resizes input and output matrices. Tied and untied output heads and
output biases are handled explicitly. The resulting model and tokenizer must
save, reload, and perform a forward pass.

Compositional initialization is only an initialization heuristic. A single new
token cannot exactly reproduce a multi-token sequence because positional
representations and transformer operations are nonlinear. Continued language
model training is required to integrate new tokens.

### Command-Line Interface

Provide one installed CLI with these subcommands:

- `token2token map`
- `token2token adapt-tokenizer`
- `token2token initialize-model`
- `token2token evaluate`

The existing scripts delegate to the supported implementation and contain no
hard-coded model or dataset execution.

## Error Handling

Public functions raise specific `ValueError`, `TypeError`, or file/schema
exceptions with actionable messages. Unsupported tokenizer models, missing
columns, empty corpora, exhausted merge queues, duplicate tokens, protected-ID
replacement attempts, invalid JSON, mismatched embeddings, and unavailable
optional tokenizers are tested failure modes. Broad exception swallowing is
removed from critical paths.

## Test Strategy

All behavior changes follow red-green-refactor development. The suite contains:

- regression tests for every audited defect;
- offline dataset and synthetic BPE tokenizer fixtures;
- normalized CPE and multiprocessing-equivalence tests;
- old and new JSON schema round-trip tests;
- tokenizer ID, special-token, merge, collision, and round-trip invariants;
- Serbian Latin and Cyrillic normalization tests;
- exact unchanged-embedding-copy tests;
- formula tests for every initialization strategy;
- tied and untied language-model-head tests;
- model save, reload, and forward-pass integration tests;
- CLI help and smoke tests;
- opt-in network tests for a tiny public causal LM and Qwen tokenizer.

## Evaluation

Evaluate the original tokenizer, append mode, and recycle mode on Serbian Latin
and Cyrillic text. Report tokens per word and sentence, characters per token,
unknown-token rate, round-trip accuracy, protected-text tokenization drift,
encoding throughput, preserved and replaced IDs, and vocabulary utilization.

Embedding evaluation compares random, global-mean, constituent-mean,
length-weighted, and mapping-weighted initialization. Mechanical correctness is
reported separately from linguistic quality. No semantic benefit is claimed
without downstream or continued-pretraining evidence.

## Documentation Deliverables

- `docs/audit.md`: defect, cause, reproducing test, correction, and status.
- `docs/tokenizer-adaptation.md`: append/recycle algorithms and script policy.
- `docs/embedding-initialization.md`: formulas, API, and limitations.
- `docs/evaluation-report.md`: commands, environment, measurements, caveats.
- `docs/migration.md`: compatibility and behavior changes.
- Updated README and CLI examples.

## Acceptance Criteria

The rehabilitation is complete only when:

1. A clean environment can install the package with declared dependencies.
2. Formatting, linting, static checks, unit tests, and integration tests pass.
3. Old JSON mappings load and old public calls remain usable.
4. Simple and multiprocessing CPE rankings and normalized scores agree.
5. Tokenizer adaptation satisfies all recorded ID and round-trip invariants.
6. Both append and recycle modes produce reloadable tokenizers.
7. All embedding initialization formulas are verified numerically.
8. A transformed tiny model reloads and completes a forward pass.
9. Serbian tokenizer measurements and limitations are documented reproducibly.
10. Every critical audit finding has a linked regression test and disposition.

## Non-Goals

- Claiming that sentence-level token association is exact word alignment.
- Claiming compositional initialization removes the need for continued training.
- Supporting arbitrary non-BPE tokenizer surgery in this release.
- Bundling large model weights or datasets in Git.
- Silently removing actively used multilingual tokens.
