# Token2token Rehabilitation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a compatibility-preserving, fully tested fork that builds bilingual token mappings, safely adapts BPE tokenizers for Serbian, initializes compositional token embeddings, saves reloadable models, and reports reproducible evaluation results.

**Architecture:** Preserve `Token2token` and `Word2word` as public facades while separating dataset handling, scoring, tokenizer adaptation, embedding initialization, and evaluation into testable functions. Offline synthetic fixtures prove correctness; explicitly marked network tests validate a tiny public causal LM and the Qwen tokenizer without making routine tests depend on external services.

**Tech Stack:** Python 3.12, setuptools via `pyproject.toml`, Hugging Face Transformers/Datasets/Tokenizers, PyTorch, NumPy, pytest, pytest-cov, Ruff, and GitHub Actions.

---

## File Structure

- `pyproject.toml`: package metadata, dependencies, CLI entry point, pytest and Ruff configuration.
- `requirements.txt`: compatibility install list generated from runtime requirements.
- `requirements-dev.txt`: test and development tools.
- `constraints.txt`: tested dependency bounds.
- `token2token/corpora.py`: aligned-corpus loading, validation, reversal, limiting, and tokenization.
- `token2token/methods.py`: count construction, CPE/PMI scoring, and multiprocessing.
- `token2token/token2token.py`: compatible token-mapping facade and serialization.
- `token2token/word2word.py`: compatible word-mapping facade and tokenizer adapters.
- `token2token/cli.py`: supported command-line interface.
- `token2token/tokenizer_extension/training.py`: robust continued-BPE merge training.
- `token2token/tokenizer_extension/adaptation.py`: append/recycle workflows and manifests.
- `token2token/tokenizer_extension/composition.py`: old-token constituent plans.
- `token2token/tokenizer_extension/models.py`: embedding initialization and model save/reload support.
- `token2token/evaluation.py`: tokenizer and initialization metrics.
- `tests/`: offline unit, regression, CLI, and integration tests.
- `tests/network/`: opt-in external tokenizer/model tests.
- `docs/`: audit, migration, algorithms, and measured evaluation report.

## Task 1: Reproducible Environment And Test Harness

**Files:**
- Create: `pyproject.toml`
- Create: `requirements-dev.txt`
- Create: `constraints.txt`
- Create: `.gitattributes`
- Create: `tests/test_package.py`
- Modify: `requirements.txt`
- Modify: `setup.py`

- [ ] **Step 1: Create Python 3.12 environment**

Run:

```powershell
& 'F:\StabilityMatrix\Data\Assets\Python\cpython-3.12.11-windows-x86_64-none\python.exe' -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip build
```

Expected: `.venv\Scripts\python.exe --version` reports Python 3.12.11.

- [ ] **Step 2: Write failing clean-import test**

Create `tests/test_package.py`:

```python
def test_public_import_surface():
    import token2token

    assert token2token.Token2token
    assert token2token.Word2word
    assert token2token.adapt_tokenizer
```

- [ ] **Step 3: Verify the test cannot run in the undeclared environment**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_package.py -v`

Expected: FAIL because pytest and required package dependencies are not declared or installed.

- [ ] **Step 4: Add authoritative package metadata**

Define Python `>=3.10`, runtime dependencies `datasets`, `numpy`, `requests`, `tokenizers`, `tqdm`, `transformers`, and `torch`; optional `word` dependencies; a `dev` extra; and entry point `token2token = token2token.cli:main`. Keep `setup.py` as a minimal `setuptools.setup()` compatibility shim.

- [ ] **Step 5: Install and verify**

Run:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]" -c constraints.txt
.\.venv\Scripts\python.exe -m pytest tests/test_package.py -v
.\.venv\Scripts\python.exe -m build
```

Expected: one passing test and both wheel and source distribution in `dist/`.

- [ ] **Step 6: Commit foundation**

```powershell
git add pyproject.toml setup.py requirements.txt requirements-dev.txt constraints.txt .gitattributes tests/test_package.py
git commit -m "build: add reproducible package and test environment"
```

## Task 2: Correct Offline Dataset Processing

**Files:**
- Create: `token2token/corpora.py`
- Create: `tests/test_corpora.py`
- Modify: `token2token/utils.py`

- [ ] **Step 1: Write failing tests for normal and reversed aligned rows**

Use `datasets.Dataset.from_dict` with `src_text=["hello"]` and `tgt_text=["zdravo"]`. Assert that an injected whitespace tokenizer produces `{"en": ["hello"], "sr": ["zdravo"]}` and that `reverse=True` swaps columns for every row rather than interpreting row indices as booleans.

- [ ] **Step 2: Verify regression failure**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_corpora.py -v`

Expected: FAIL at the old `ds.map(preprocess, reverse)` call.

- [ ] **Step 3: Implement explicit corpus adapter**

Expose:

```python
def build_aligned_dataset(
    lang1: str,
    lang2: str,
    tokenizer1,
    tokenizer2,
    source,
    *,
    column1: str = "src_text",
    column2: str = "tgt_text",
    split: str = "train",
    reverse: bool = False,
    n_lines: int | None = None,
): ...
```

Use a closure over `reverse`, validate both columns before mapping, and call `take(n_lines)` once. Keep `utils.build_dataset` as a forwarding compatibility wrapper.

- [ ] **Step 4: Add failure tests**

Assert actionable `ValueError` messages for missing columns, empty rows, nonpositive `n_lines`, and tokenizers without a usable tokenization interface.

- [ ] **Step 5: Verify corpus suite**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_corpora.py -v`

Expected: all corpus tests pass without network access.

- [ ] **Step 6: Commit dataset repair**

```powershell
git add token2token/corpora.py token2token/utils.py tests/test_corpora.py
git commit -m "fix: make aligned corpus preprocessing deterministic"
```

## Task 3: Normalize CPE And Correct Frequency Cutoffs

**Files:**
- Create: `tests/test_methods.py`
- Modify: `token2token/methods.py`

- [ ] **Step 1: Write failing CPE equivalence test**

Use counts where source token `1` occurs ten times and assert both implementations return `[(10, 0.26), (11, 0.2)]` within `pytest.approx`.

- [ ] **Step 2: Verify scale mismatch**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_methods.py::test_cpe_implementations_agree -v`

Expected: FAIL because multiprocessing returns `2.6` and `2.0`.

- [ ] **Step 3: Implement one canonical scorer**

Create a pure `_score_source_token(...)` returning normalized CPE. Make both serial and multiprocessing wrappers call it. Add `score_mode="normalized" | "legacy_raw"`; implement legacy raw as normalized score multiplied by source count.

- [ ] **Step 4: Write failing frequency-cutoff test**

Construct tokenizer IDs `2`, `100`, and `9000` with observed counts `1`, `8`, and `20`. With cutoff two, assert collocate IDs are `{100, 9000}`, not IDs below two or the numerically smallest IDs.

- [ ] **Step 5: Implement frequency-ranked collocate sets**

Expose:

```python
def most_frequent_ids(counts: dict[int, int], limit: int | None) -> set[int]: ...
```

Pass source and target collocate-ID sets into `update_dicts`; retain positional compatibility for existing callers.

- [ ] **Step 6: Add count and edge-case tests**

Cover repeated sentence tokens, zero cutoff, absent collocates, negative normalized scores, deterministic tie ordering, and `num_workers=1`.

- [ ] **Step 7: Verify methods suite**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_methods.py -v`

Expected: all scoring and counting tests pass.

- [ ] **Step 8: Commit scoring repair**

```powershell
git add token2token/methods.py tests/test_methods.py
git commit -m "fix: normalize CPE scoring and rank cutoffs by frequency"
```

## Task 4: Repair Mapping Serialization And Compatibility

**Files:**
- Create: `tests/fixtures/legacy-en-fr.json`
- Create: `tests/test_mapping.py`
- Modify: `token2token/token2token.py`

- [ ] **Step 1: Write failing legacy-load and `load` alias tests**

Load an unversioned fixture through both `Token2token(path=...)` and `Token2token.load(path=...)`. Assert source lookup, target scores, vocabularies, and summary values are identical.

- [ ] **Step 2: Verify failures**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_mapping.py -v`

Expected: FAIL because `load` is absent and unique target counting uses `(id, score)` tuples.

- [ ] **Step 3: Implement version-tolerant loading and summaries**

Add `FORMAT_VERSION = 1`, a `load` classmethod accepting old positional language arguments or `path`, schema validation with backward-compatible defaults, target-ID-only summary counting, and zero-mapping handling.

- [ ] **Step 4: Write forward/reverse/PMI save tests**

Assert forward output always saves, reverse output saves when requested, tokenizer names are oriented correctly, scores remain floats, and the PMI path does not pass an obsolete positional argument.

- [ ] **Step 5: Repair `make` orchestration**

Use one limited dataset view, corrected frequency sets, canonical CPE, explicit metadata, and keyword-only save calls. Add `save_reverse=False` and `score_mode="normalized"` without breaking existing positional arguments.

- [ ] **Step 6: Verify mapping suite**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_mapping.py -v`

Expected: legacy and versioned round trips pass.

- [ ] **Step 7: Commit mapping repair**

```powershell
git add token2token/token2token.py tests/fixtures/legacy-en-fr.json tests/test_mapping.py
git commit -m "fix: restore compatible mapping serialization"
```

## Task 5: Repair Word Mapping And CLI Entry Points

**Files:**
- Create: `token2token/cli.py`
- Create: `tests/test_word2word.py`
- Create: `tests/test_cli.py`
- Modify: `token2token/word2word.py`
- Modify: `make.py`
- Modify: `make_tokenizer.py`
- Modify: `transform_weights.py`

- [ ] **Step 1: Write failing word-tokenizer adapter tests**

Exercise an object with `.tokenize`, a callable tokenizer, and an object with `.morphs`. Assert each returns `list[str]`; assert unavailable optional language packages raise an installation message naming the correct extra.

- [ ] **Step 2: Write failing CLI tests**

Call `main(["map", "--help"])`, `main(["adapt-tokenizer", "--help"])`, `main(["initialize-model", "--help"])`, and `main(["evaluate", "--help"])`. Assert exit code zero and that importing old scripts performs no model download or hard-coded execution.

- [ ] **Step 3: Verify failures**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_word2word.py tests/test_cli.py -v`

Expected: FAIL on obsolete save/constructor calls, inverted CLI selection, and hard-coded execution.

- [ ] **Step 4: Repair `Word2word`**

Use the common corpus and scoring layers, retain the caller's requested direction, save through keyword arguments, and instantiate the inherited facade with complete vocabularies and reverse maps.

- [ ] **Step 5: Implement CLI parser**

Define `main(argv: Sequence[str] | None = None) -> int` with the four documented subcommands. Convert legacy scripts into thin `if __name__ == "__main__": raise SystemExit(...)` wrappers.

- [ ] **Step 6: Verify CLI and word suite**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_word2word.py tests/test_cli.py -v`

Expected: all tests pass and imports have no side effects.

- [ ] **Step 7: Commit interfaces**

```powershell
git add token2token/word2word.py token2token/cli.py make.py make_tokenizer.py transform_weights.py tests/test_word2word.py tests/test_cli.py
git commit -m "fix: restore word mappings and supported CLI"
```

## Task 6: Make Continued BPE Training Total And Deterministic

**Files:**
- Create: `token2token/tokenizer_extension/training.py`
- Create: `tests/tokenizer_extension/test_training.py`
- Modify: `token2token/tokenizer_extension/train_vocab_extension.py`

- [ ] **Step 1: Write failing training tests**

Use a synthetic `tokenizers.Tokenizer` and corpus. Assert deterministic vocab/merge order, requested-size capping when the heap is exhausted, duplicate concatenation rejection, minimum frequency enforcement, maximum token length, and distinct split sequences that concatenate to the same text.

- [ ] **Step 2: Verify current failures**

Run: `.\.venv\Scripts\python.exe -m pytest tests/tokenizer_extension/test_training.py -v`

Expected: FAIL on empty `heappop`, joined-string key collisions, and absent collision checks.

- [ ] **Step 3: Implement robust trainer**

Represent word forms by token tuples rather than concatenated dictionary keys. Store heap entries as `(-frequency, pair)` for deterministic ties, stop on an empty queue, reject tokens already in the base vocab or generated set, and return a `TrainingResult` containing requested and produced sizes plus the exhaustion reason.

- [ ] **Step 4: Preserve compatibility wrapper**

Keep `train_vocab_extension(...) -> dict` in the old module and translate `TrainingResult` into the old `vocab`, `merges`, `pair_freqs`, and `word_freqs` keys plus nonbreaking metadata keys.

- [ ] **Step 5: Verify training suite**

Run: `.\.venv\Scripts\python.exe -m pytest tests/tokenizer_extension/test_training.py -v`

Expected: all deterministic and exhaustion tests pass.

- [ ] **Step 6: Commit BPE trainer**

```powershell
git add token2token/tokenizer_extension/training.py token2token/tokenizer_extension/train_vocab_extension.py tests/tokenizer_extension/test_training.py
git commit -m "fix: make continued BPE training deterministic and bounded"
```

## Task 7: Implement Safe Append And Recycle Adaptation

**Files:**
- Create: `token2token/tokenizer_extension/adaptation.py`
- Create: `tests/tokenizer_extension/test_adaptation.py`
- Modify: `token2token/tokenizer_extension/pruning.py`
- Modify: `token2token/tokenizer_extension/extension.py`
- Modify: `token2token/extend.py`
- Modify: `token2token/utils.py`

- [ ] **Step 1: Write failing BPE validation and ID tests**

Assert non-BPE tokenizers fail clearly; shuffled JSON vocab insertion order still replaces the requested numeric ID; special IDs cannot be recycled; duplicate new tokens fail; `new_merges=None` is accepted; and all unchanged token IDs remain identical.

- [ ] **Step 2: Verify failures**

Run: `.\.venv\Scripts\python.exe -m pytest tests/tokenizer_extension/test_adaptation.py -v`

Expected: FAIL on positional-ID replacement and `None` merge iteration.

- [ ] **Step 3: Implement adaptation models**

Define immutable `TokenAssignment`, `AdaptationManifest`, and `AdaptationResult` dataclasses. Implement `append_tokens(...)` and `recycle_tokens(...)`; replacement must locate a vocab entry by its stored ID and preserve every protected ID.

- [ ] **Step 4: Write failing Serbian script-policy tests**

Test `preserve` with `ljubav` and `љубав`, `latinize` mapping `љубав` to `ljubav` before both training and encoding, and rejection of unknown script modes. Assert no implicit Cyrillic or CJK pruning occurs.

- [ ] **Step 5: Implement consistent normalization**

Build the normalizer before corpus encoding and retain the same normalizer in the saved tokenizer. Keep `add_translit_normilizer` as a deprecated compatibility alias to a correctly named function.

- [ ] **Step 6: Implement adaptation orchestration**

Change `adapt_tokenizer` to accept `mode`, `script_mode`, `text_column`, tokenizer objects or names, and iterable corpora. Return path strings by default for compatibility and `AdaptationResult` with `return_result=True`. Never return nonexistent paths when no dataset is supplied.

- [ ] **Step 7: Verify adaptation suite**

Run: `.\.venv\Scripts\python.exe -m pytest tests/tokenizer_extension/test_adaptation.py -v`

Expected: append and recycle tokenizers save, reload, round-trip, and satisfy manifest invariants.

- [ ] **Step 8: Commit tokenizer adaptation**

```powershell
git add token2token/tokenizer_extension/adaptation.py token2token/tokenizer_extension/pruning.py token2token/tokenizer_extension/extension.py token2token/extend.py token2token/utils.py tests/tokenizer_extension/test_adaptation.py
git commit -m "feat: add safe append and recycle tokenizer adaptation"
```

## Task 8: Record Constituent Plans For Collapsed Tokens

**Files:**
- Create: `token2token/tokenizer_extension/composition.py`
- Create: `tests/tokenizer_extension/test_composition.py`

- [ ] **Step 1: Write failing constituent-plan tests**

For each candidate token, encode with the original tokenizer using `add_special_tokens=False`. Assert the plan records token string, new ID, old constituent IDs, constituent token strings, character lengths, and optional bilingual candidates. Reject empty, unknown-only, recursive-new-token, and special-token constituents.

- [ ] **Step 2: Verify missing API**

Run: `.\.venv\Scripts\python.exe -m pytest tests/tokenizer_extension/test_composition.py -v`

Expected: FAIL because constituent plans do not exist.

- [ ] **Step 3: Implement composition plans**

Expose:

```python
def build_composition_plan(
    old_tokenizer,
    new_token_to_id: Mapping[str, int],
    *,
    bilingual_mapping=None,
) -> dict[int, CompositionPlan]: ...
```

Normalize bilingual weights to sum to one after discarding invalid target IDs. Serialize plans into the adaptation manifest and a standalone JSON audit file.

- [ ] **Step 4: Verify composition suite**

Run: `.\.venv\Scripts\python.exe -m pytest tests/tokenizer_extension/test_composition.py -v`

Expected: all constituent and serialization tests pass.

- [ ] **Step 5: Commit composition planning**

```powershell
git add token2token/tokenizer_extension/composition.py tests/tokenizer_extension/test_composition.py
git commit -m "feat: record old-token constituents for new tokens"
```

## Task 9: Implement And Verify Embedding Initialization

**Files:**
- Create: `tests/tokenizer_extension/test_models.py`
- Modify: `token2token/tokenizer_extension/models.py`

- [ ] **Step 1: Write failing numerical formula tests**

Create deterministic embedding rows and assert exact results for `random`, `global_mean`, `constituent_mean`, `length_weighted`, and `mapping_weighted`. Include empty constituents, invalid IDs, zero weights, and seeded random initialization.

- [ ] **Step 2: Verify behavioral failures**

Run: `.\.venv\Scripts\python.exe -m pytest tests/tokenizer_extension/test_models.py -v`

Expected: FAIL because length- and mapping-weighted strategies are absent and constituent tokenization bypasses the full tokenizer pipeline.

- [ ] **Step 3: Implement strategy functions**

Each initializer accepts immutable previous weights plus a `CompositionPlan` and returns one detached row. Validate dimensions and IDs before mutating a model.

- [ ] **Step 4: Write failing model-invariant tests**

Construct tiny `GPT2LMHeadModel` instances from local `GPT2Config`. Assert unchanged input rows are bit-identical, append mode resizes, recycle mode does not resize, tied weights remain tied, untied output rows and biases are initialized consistently, and operation logs list every affected ID once.

- [ ] **Step 5: Implement transactional model modification**

Clone input/output weights before resize, calculate every replacement row before mutation, copy preserved rows, apply initialized rows, restore or retie heads as required, and return a complete `EmbeddingAudit`.

- [ ] **Step 6: Verify model suite**

Run: `.\.venv\Scripts\python.exe -m pytest tests/tokenizer_extension/test_models.py -v`

Expected: all numerical and model-invariant tests pass.

- [ ] **Step 7: Commit embedding implementation**

```powershell
git add token2token/tokenizer_extension/models.py tests/tokenizer_extension/test_models.py
git commit -m "feat: initialize collapsed-token embeddings compositionally"
```

## Task 10: Complete Model Transformation And Reload

**Files:**
- Create: `tests/test_weights.py`
- Modify: `token2token/weights.py`
- Modify: `token2token/cli.py`
- Modify: `token2token/__init__.py`

- [ ] **Step 1: Write failing orchestration test**

Using a temporary tokenizer and tiny GPT-2 model, call `reinitialize_weights` with objects rather than network identifiers. Assert it returns a transformation result, saves model/tokenizer/manifests, reloads with `AutoModelForCausalLM` and `AutoTokenizer`, and completes a no-gradient forward pass.

- [ ] **Step 2: Verify current stub failure**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_weights.py -v`

Expected: FAIL because current functions return empty mappings and never modify or save a model.

- [ ] **Step 3: Implement transformation orchestrator**

Accept model/tokenizer objects or pretrained identifiers, adaptation result or paths, composition plans, initialization strategy, output directory, and optional mapping. Remove global `n_lines`; honor every function argument. Save `embedding_audit.json` and return a typed result.

- [ ] **Step 4: Connect CLI and exports**

Wire `initialize-model` arguments to the orchestrator and export stable public functions from `token2token.__init__` without importing unavailable optional word tokenizers.

- [ ] **Step 5: Verify transformation**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_weights.py tests/test_cli.py -v`

Expected: save/reload/forward and CLI tests pass offline.

- [ ] **Step 6: Commit transformation**

```powershell
git add token2token/weights.py token2token/cli.py token2token/__init__.py tests/test_weights.py tests/test_cli.py
git commit -m "feat: produce reloadable transformed language models"
```

## Task 11: Add Reproducible Serbian Evaluation

**Files:**
- Create: `token2token/evaluation.py`
- Create: `tests/fixtures/serbian_eval.jsonl`
- Create: `tests/test_evaluation.py`
- Create: `tests/network/test_hub_integration.py`
- Modify: `token2token/cli.py`

- [ ] **Step 1: Write failing metric tests**

Use paired Latin/Cyrillic Serbian sentences and assert exact calculations for token count, words, fertility, characters per token, unknown rate, round-trip rate, protected-text drift, vocabulary usage, and timed throughput result structure.

- [ ] **Step 2: Verify missing evaluator**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_evaluation.py -v`

Expected: FAIL because the evaluation API does not exist.

- [ ] **Step 3: Implement deterministic evaluator**

Expose `evaluate_tokenizer(tokenizer, texts, *, baseline=None, warmup=1, repeats=3)` and JSON/Markdown renderers. Timing reports median and range; correctness metrics remain deterministic.

- [ ] **Step 4: Implement initialization comparison**

Report row norms, cosine similarity to constituent means, preserved-row maximum error, model reload result, and forward-pass result for every strategy. Label structural metrics separately from linguistic evidence.

- [ ] **Step 5: Add opt-in network tests**

Mark tests with `@pytest.mark.network`. Download a tiny public causal LM for full transformation and `Qwen/Qwen3.5-0.8B` tokenizer files only for Serbian tokenizer measurements. Store caches outside the repository.

- [ ] **Step 6: Verify offline evaluation**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_evaluation.py -v`

Expected: all offline metric and report tests pass.

- [ ] **Step 7: Run network integration**

Run:

```powershell
$env:HF_HOME='C:\Users\sasa5\.cache\huggingface'
.\.venv\Scripts\python.exe -m pytest tests/network/test_hub_integration.py -m network -v
```

Expected: tiny model transforms and reloads; Qwen tokenizer evaluation produces a result JSON. If a remote identifier is unavailable, record the exact HTTP/repository error and substitute the smallest maintained public causal LM or current Qwen tokenizer after verifying its official identifier.

- [ ] **Step 8: Commit evaluation code**

```powershell
git add token2token/evaluation.py token2token/cli.py tests/fixtures/serbian_eval.jsonl tests/test_evaluation.py tests/network/test_hub_integration.py
git commit -m "feat: add reproducible Serbian tokenizer evaluation"
```

## Task 12: Audit Documentation, CI, And Final Verification

**Files:**
- Create: `docs/audit.md`
- Create: `docs/tokenizer-adaptation.md`
- Create: `docs/embedding-initialization.md`
- Create: `docs/evaluation-report.md`
- Create: `docs/migration.md`
- Create: `.github/workflows/test.yml`
- Modify: `.github/workflows/python-publish.yml`
- Modify: `README.md`
- Remove: `extension.json`

- [ ] **Step 1: Document every audited defect**

For each critical finding, record original file/behavior, root cause, regression test, corrected behavior, compatibility impact, commit, and verification command. Include unresolved methodological limitations as explicit caveats.

- [ ] **Step 2: Write user and research documentation**

Document installation, mapping, append/recycle adaptation, Serbian script modes, compositional formulas, CLI commands, manifests, evaluation metrics, and the requirement for continued pretraining.

- [ ] **Step 3: Replace invalid generated artifact policy**

Remove invalid `extension.json`; add generated outputs to `.gitignore`; use valid test fixtures and documented output directories.

- [ ] **Step 4: Add CI tests before publish**

Test Python 3.10, 3.11, and 3.12 with install, Ruff, compile, and pytest steps. Make publish depend on a successful test job and use the built distributions from that workflow.

- [ ] **Step 5: Run complete local verification**

Run:

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m compileall -q token2token tests
.\.venv\Scripts\python.exe -m pytest -m "not network" --cov=token2token --cov-report=term-missing -v
.\.venv\Scripts\python.exe -m build
.\.venv\Scripts\python.exe -m pip check
git diff --check
```

Expected: zero lint errors, compile exit zero, zero failed tests, successful wheel/sdist build, no dependency conflicts, and no whitespace errors.

- [ ] **Step 6: Verify clean wheel installation**

Create a temporary clean virtual environment, install the built wheel with constraints, import the package, run `token2token --help`, and execute the offline smoke mapping and tiny-model transformation.

- [ ] **Step 7: Generate final reports**

Run the evaluation CLI for the synthetic tokenizer, tiny model, and Qwen tokenizer. Store exact environment versions, commands, raw JSON, Markdown summary, timing caveats, and unsuccessful experiments in `docs/evaluation-report.md`.

- [ ] **Step 8: Commit final documentation and CI**

```powershell
git add .github README.md docs .gitignore
git add -u extension.json
git commit -m "docs: publish audit and verified evaluation results"
```

- [ ] **Step 9: Push branch and inspect CI**

Run:

```powershell
git push -u origin repair/v1.1
gh run list --branch repair/v1.1 --limit 5
```

Expected: the branch exists on `sasa5linkar/token2token` and its test workflow succeeds.

- [ ] **Step 10: Perform requirement-by-requirement completion audit**

Compare every design acceptance criterion and implementation-plan checkbox with committed files, test output, build artifacts, network results, and CI status. Keep the goal active for any missing or indirect evidence.
