# Rehabilitation Audit

Audit date: 2026-07-19

Branch: `repair/v1.1`
Upstream baseline: `d52d1e1`

## Corrected Defects

| Area | Original defect and root cause | Regression evidence | Corrected behavior | Commit |
|---|---|---|---|---|
| Packaging | Runtime dependencies and entry points were split across incomplete setup files. | `tests/test_package.py` | `pyproject.toml` is authoritative; clean build and editable install are supported. | `00641b1` |
| Cross-version constraints | The initially generated lock pinned NumPy 2.5.1 for every supported interpreter, but that release has no Python 3.10 or 3.11 distribution. | `.github/workflows/test.yml` on Python 3.10-3.12 | Environment markers select NumPy 2.2.6 below Python 3.12 and retain the locally verified 2.5.1 pin on Python 3.12. | Final CI fix |
| Corpus reversal | `Dataset.map` received `reverse` positionally, so row indices could act as booleans. | `tests/test_corpora.py` | A closure captures direction; columns and row limits are validated once. | `37cfe15` |
| Corpus inputs | The old path required a remote dataset and could repeatedly call `take`. | `tests/test_corpora.py` | In-memory datasets, streams, deterministic limits, and clear text errors work offline. | `37cfe15` |
| CPE scale | Serial CPE divided by source frequency; multiprocessing returned the unnormalized numerator. | `tests/test_methods.py::test_cpe_implementations_agree` | Both paths call one canonical scorer; `legacy_raw` is explicit. | `dff1236` |
| Frequency cutoff | Token IDs below `cutoff` were treated as frequent, regardless of corpus counts. | `tests/test_methods.py` | Collocate IDs are selected by observed frequency with deterministic ties. | `dff1236` |
| Mapping summary | Unique targets were counted as `(id, score)` pairs and empty mappings divided by zero. | `tests/test_mapping.py` | Target IDs alone are counted; empty summaries are valid. | `5767683` |
| Mapping JSON | Save calls used incompatible positional layouts; reverse and PMI paths could fail. | `tests/test_mapping.py` | Versioned forward/reverse JSON uses keyword orchestration and still loads old unversioned files. | `5767683` |
| Word direction | `Word2word.make` sorted language codes, changing the caller's requested direction. | `tests/test_word2word.py` | Direction is retained and a complete reverse facade is created separately. | `d1e13cf` |
| Word tokenizers | Modules, callables, `.tokenize`, `.morphs`, and optional packages were handled inconsistently. | `tests/test_word2word.py` | One strict adapter returns `list[str]`; missing packages name the `word` extra. | `d1e13cf` |
| CLI dispatch | `--word2word` selected `Token2token`; one required argument used a string as a boolean. | `tests/test_cli.py` | Four supported subcommands dispatch correctly and accept legacy language flags. | `d1e13cf` |
| Script side effects | `make_tokenizer.py` and `transform_weights.py` ran hard-coded Qwen jobs on import. | `tests/test_cli.py::test_legacy_script_import_has_no_execution` | All old scripts are import-safe wrappers around the installed CLI. | `d1e13cf` |
| BPE exhaustion | `heappop` ran until the requested size even when no pair remained. | `tests/tokenizer_extension/test_training.py` | Training stops with explicit exhaustion metadata. | `bbe7592` |
| BPE collisions | Token sequences were keyed by concatenated strings, merging distinct segmentations. | `tests/tokenizer_extension/test_training.py` | Tuple-valued word states preserve segmentation identity; duplicate concatenations are rejected. | `bbe7592` |
| BPE determinism | Queue ties, minimum frequency, existing tokens, and length constraints were not total. | `tests/tokenizer_extension/test_training.py` | Heap ordering and all bounds are deterministic and tested. | `bbe7592` |
| Recycled IDs | JSON object position was mistaken for the stored numeric token ID. | `tests/tokenizer_extension/test_adaptation.py` | Replacement resolves entries by their numeric value and preserves every other ID. | `aa828d2` |
| Protected tokens | Special IDs could be recycled and non-BPE tokenizers could enter BPE surgery. | `tests/tokenizer_extension/test_adaptation.py` | BPE type, special IDs, configured protected IDs, duplicates, and merges are validated first. | `aa828d2` |
| Script policy | Cyrillic/CJK pruning was implicit and the Serbian transliteration table was corrupted. | `tests/tokenizer_extension/test_adaptation.py` | Pruning is explicit; ASCII source escapes produce verified Serbian mappings at runtime. | `aa828d2` |
| Fake outputs | Adaptation without a dataset returned paths that did not exist. | `tests/tokenizer_extension/test_adaptation.py` | A corpus is required and every returned path is created and reloadable. | `aa828d2` |
| Composition provenance | New tokens had no record of the old rows from which they were formed. | `tests/tokenizer_extension/test_composition.py` | Full-pipeline constituent IDs, strings, lengths, and bilingual candidates are saved. | `54baeb7` |
| Embedding formulas | Only random/global/constituent means existed; constituent tokenization bypassed the full pipeline. | `tests/tokenizer_extension/test_models.py` | Five exact formulas consume validated composition plans. | `90945f1` |
| Model mutation | All rows were reinitialized before selective copying; tied/untied heads and bias handling were incomplete. | `tests/tokenizer_extension/test_models.py` | Rows are computed from immutable snapshots, then applied; unchanged rows remain bit-identical. | `90945f1` |
| Weight workflow | `weights.py` contained empty stubs, swallowed errors, used global `n_lines`, and never saved a model. | `tests/test_weights.py` | Typed transformation saves audits/model/tokenizer, reloads Auto classes, and runs inference. | `78d0522` |
| Evaluation | No deterministic Serbian or structural initialization evaluation existed. | `tests/test_evaluation.py`, `tests/network/test_hub_integration.py` | Correctness, timing, drift, row diagnostics, tiny-model, and Qwen tokenizer checks are reproducible. | `10854b3` |
| Release safety | The release workflow could publish placeholder builds without tests. | `.github/workflows/test.yml`, `.github/workflows/python-publish.yml` | Python 3.10-3.12 CI gates release build and trusted publishing. | Final documentation commit |
| Action runtime | Older GitHub Action majors emitted Node 20 deprecation annotations on hosted runners. | GitHub Actions run `29697205639` | Workflows use maintained Node 24 action majors: checkout v7, setup-python v6, upload-artifact v7, and download-artifact v8. | Final CI maintenance |
| Generated artifact | Root `extension.json` was a malformed, encoding-corrupted generated tokenizer dump. | Final `git diff --check`, build, and clean-wheel checks | The artifact is removed; generated model/tokenizer directories are ignored. | Final documentation commit |

## Intentional Compatibility Decisions

- `Token2token.make`, `Token2token.load`, constructors, callable lookup, and old JSON remain supported.
- Historical raw CPE values remain available as `score_mode="legacy_raw"`.
- `Word2word.make` and top-level scripts remain available.
- `adapt_tokenizer` returns the historical three paths unless `return_result=True`.
- Misspelled `add_translit_normilizer` remains as a deprecated alias.
- `reinitialize_old=True` now raises a specific error. Its previous implementation was an empty/partial algorithm and silently suggested work had been done.

## Residual Risks And Methodological Limits

- Sentence-level co-occurrence is association, not token alignment or translation probability.
- BPE adaptation supports BPE model JSON only. Unigram, WordPiece, and SentencePiece surgery is rejected.
- Recycle mode is mechanically safe but cannot decide whether a selected token is semantically expendable.
- Serbian `latinize` is deterministic, but Latin digraph boundaries can be linguistically ambiguous. `cyrillic` has the inverse ambiguity.
- A collapsed token embedding cannot reproduce a multi-token transformer computation exactly because positions, attention, and nonlinear layers change.
- Continued pretraining is required before claiming useful Serbian behavior.
- The Serbian evaluation fixture is intentionally small. It validates code and exposes structural changes; it is not a benchmark.
- Timing values are machine- and cache-dependent.
- The Windows Python runtime warns about one malformed certificate-store entry. Hub downloads and TLS tests succeeded, but the warning is documented rather than suppressed.
- Hugging Face caching ran without symlinks on Windows, which can use more disk space.
