# Verified Evaluation Report

Evaluation date: 2026-07-19

Machine: Windows, CPU execution
Branch before report commit: `10854b36cb01a3688b0e8b8fa9bc4658d1ce72b1`

## Environment

| Component | Version |
|---|---:|
| Python | 3.12.11 |
| datasets | 4.8.5 |
| NumPy | 2.5.1 |
| pytest | 9.1.1 |
| tokenizers | 0.22.2 |
| PyTorch | 2.13.0+cpu |
| Transformers | 5.14.1 |

Hub assets:

- `Qwen/Qwen3.5-0.8B`, tokenizer snapshot `2fc06364715b967f1860aea9cf38778875588b17`.
- `hf-internal-testing/tiny-random-gpt2`, snapshot `71034c5d8bde858ff824298bdedc65515b97d2b9`.

## Test Results

- Offline: 104 passed, 2 network tests deselected.
- Network: 2 passed.
- Tiny public model: append, initialize, save, Auto reload, and forward pass succeeded.
- Qwen 3.5: tokenizer-only Serbian evaluation succeeded.

## Distribution Verification

- Built `token2token-1.1.0.dev0.tar.gz` and
  `token2token-1.1.0.dev0-py3-none-any.whl` from the source tree.
- Installed the wheel with `constraints.txt` into a new Python 3.12 virtual
  environment; `pip check` reported no broken requirements.
- Confirmed that `token2token` imported from the clean environment's
  `site-packages`, rather than from the repository.
- Confirmed that the installed CLI exposes `map`, `adapt-tokenizer`,
  `initialize-model`, and `evaluate`.
- The clean-wheel smoke test built an English-Serbian mapping, appended one BPE
  token, initialized its embedding from constituents, saved and Auto-reloaded a
  five-token tiny model, and produced logits with shape `[1, 1, 5]`.

## Qwen 3.5 Serbian Tokenizer

Input: six short texts, three Serbian Latin and three parallel Cyrillic versions.

| Metric | Result |
|---|---:|
| Texts | 6 |
| Whitespace words | 14 |
| Non-whitespace characters | 58 |
| Tokens | 30 |
| Fertility (tokens/word) | 2.1429 |
| Characters/token | 1.9333 |
| Unknown rate | 0.0 |
| Exact round-trip rate | 1.0 |
| Unique IDs used | 27 |

Median cached CPU encoding time over five runs was 0.0002243 seconds for the six
texts. This timing is too small and fixture-specific to use as a general benchmark.

Raw result: [`results/qwen35_0.8b_serbian_tokenizer.json`](results/qwen35_0.8b_serbian_tokenizer.json).

## Synthetic Append And Recycle

A character-level BPE fixture was built from the same six texts with 12 reserved
unused IDs. Continued BPE produced all 12 requested tokens.

| Mode | Tokens | Fertility | Unknown rate | Vocabulary resize |
|---|---:|---:|---:|---|
| Baseline | 58 | 4.1429 | 0.0 | n/a |
| Append | 41 | 2.9286 | 0.0 | yes |
| Recycle | 41 | 2.9286 | 0.0 | no |

The 29.3% token-count reduction proves the merge and ID mechanics on this fixture.
It does not predict model quality. Exact round-trip is zero for this synthetic raw
tokenizer because its deliberately minimal decoder does not restore inter-word
spaces; Qwen's real tokenizer round-trip is 1.0.

Raw result: [`results/synthetic_serbian_adaptation.json`](results/synthetic_serbian_adaptation.json).

## Embedding Strategies

Each strategy used a fresh deterministic tiny GPT-2 model and the same appended
token. Every run preserved old input rows with maximum error `0.0`, saved and Auto-
reloaded the model/tokenizer, retained tied weights, and passed forward inference.

| Strategy | New-row norm | Cosine to constituent mean | Reload | Forward |
|---|---:|---:|---|---|
| Random | 0.067499 | -0.245983 | pass | pass |
| Global mean | 44.317039 | 1.000000 | pass | pass |
| Constituent mean | 44.317039 | 1.000000 | pass | pass |
| Length weighted | 44.317039 | 1.000000 | pass | pass |
| Mapping weighted | 49.919937 | 0.999863 | pass | pass |

Global, constituent, and length-weighted rows coincide here because the deterministic
toy weights and equal constituent lengths make their arithmetic means identical.
This is a fixture property, not a general result.

Raw result: [`results/embedding_strategy_verification.json`](results/embedding_strategy_verification.json).

## Caveats

- The fixture is a code-verification sample, not a representative Serbian corpus.
- No perplexity, continued pretraining, emotion classification, NER/NEL, or human
  evaluation was performed.
- Token-count reduction is an efficiency observation only.
- Embedding cosine values are structural and cannot establish semantic quality.
- Hub revisions are recorded because mutable model names may resolve differently later.
- Windows Hugging Face caching lacked symlink support; results are unaffected, but
  cache storage can be larger.
- The StabilityMatrix Python runtime emitted a malformed Windows certificate-store
  entry warning. HTTPS downloads completed successfully.
