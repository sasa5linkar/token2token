"""Bilingual co-occurrence counting and association scoring."""

from __future__ import annotations

import itertools as it
import math
from collections import Counter, defaultdict
from itertools import chain, product
from multiprocessing import Pool
from typing import Literal

from tqdm import tqdm

ScoreMode = Literal["normalized", "legacy_raw"]


def _validate_score_mode(score_mode: str) -> ScoreMode:
    if score_mode not in {"normalized", "legacy_raw"}:
        raise ValueError("score_mode must be 'normalized' or 'legacy_raw'")
    return score_mode


def _score_source_token(
    source_and_targets,
    x2ys,
    x2cnt,
    x2xs,
    width,
    n_trans,
    score_mode: ScoreMode,
    min_score,
):
    source_id, targets = source_and_targets
    source_count = x2cnt.get(source_id, 0)
    if source_count <= 0:
        raise ValueError(f"source token {source_id!r} has no positive occurrence count")

    candidates = sorted(targets.items(), key=lambda item: (-item[1], item[0]))[:width]
    scored = []
    for target_id, cross_count in candidates:
        normalized = cross_count / float(source_count)
        for collocate_id, collocate_count in x2xs.get(source_id, {}).items():
            collocate_total = x2cnt.get(collocate_id, 0)
            if collocate_total <= 0:
                continue
            collocate_target_count = x2ys.get(collocate_id, {}).get(target_id, 0)
            normalized -= (collocate_count / float(source_count)) * (
                collocate_target_count / float(collocate_total)
            )

        score = normalized if score_mode == "normalized" else normalized * source_count
        if min_score is not None and score <= min_score:
            continue
        scored.append((target_id, score))

    scored.sort(key=lambda item: (-item[1], item[0]))
    return source_id, scored[:n_trans]


def rerank(
    x2ys,
    x2cnt,
    x2xs,
    width,
    n_trans,
    score_mode: ScoreMode = "normalized",
    min_score=None,
    show_progress=True,
):
    """Re-rank target candidates using controlled predictive effects."""
    mode = _validate_score_mode(score_mode)
    results = {}
    items = sorted(x2ys.items(), key=lambda item: item[0])
    for source_and_targets in tqdm(items, disable=not show_progress, desc="Re-ranking"):
        source_id, scores = _score_source_token(
            source_and_targets,
            x2ys,
            x2cnt,
            x2xs,
            width,
            n_trans,
            mode,
            min_score,
        )
        results[source_id] = scores
    return results


def _rerank_mp(source_and_targets, shared_inputs):
    """Pickle-friendly worker retained for compatibility with the old module."""
    if len(shared_inputs) == 5:
        x2ys, x2cnt, x2xs, width, n_trans = shared_inputs
        score_mode, min_score = "normalized", None
    else:
        x2ys, x2cnt, x2xs, width, n_trans, score_mode, min_score = shared_inputs
    return _score_source_token(
        source_and_targets,
        x2ys,
        x2cnt,
        x2xs,
        width,
        n_trans,
        _validate_score_mode(score_mode),
        min_score,
    )


def rerank_mp(
    x2ys,
    x2cnt,
    x2xs,
    width,
    n_trans,
    num_workers,
    score_mode: ScoreMode = "normalized",
    min_score=None,
    show_progress=True,
):
    """Multiprocessing wrapper around the canonical CPE scorer."""
    mode = _validate_score_mode(score_mode)
    if num_workers <= 1 or len(x2ys) <= 1:
        return rerank(
            x2ys,
            x2cnt,
            x2xs,
            width,
            n_trans,
            score_mode=mode,
            min_score=min_score,
            show_progress=show_progress,
        )

    shared_inputs = x2ys, x2cnt, x2xs, width, n_trans, mode, min_score
    items = sorted(x2ys.items(), key=lambda item: item[0])
    work = zip(items, it.repeat(shared_inputs), strict=False)
    with Pool(processes=num_workers) as pool:
        results = pool.starmap(
            _rerank_mp,
            tqdm(work, total=len(items), disable=not show_progress, desc="Re-ranking"),
        )
    return dict(results)


def get_trans_pmi(x2ys, x2cnt, y2cnt, n_xy, n_x, n_y, width, n_trans):
    """Compute pointwise mutual information for observed token pairs."""
    if min(n_xy, n_x, n_y) <= 0:
        raise ValueError("PMI totals must be positive")
    pmi_difference = -math.log2(n_xy) + math.log2(n_x) + math.log2(n_y)
    result = {}
    for source_id, targets in tqdm(x2ys.items(), desc="PMI"):
        scores = []
        candidates = sorted(targets.items(), key=lambda item: (-item[1], item[0]))[:width]
        for target_id, count in candidates:
            pmi = (
                math.log2(count)
                - math.log2(x2cnt[source_id])
                - math.log2(y2cnt[target_id])
                + pmi_difference
            )
            scores.append((target_id, pmi))
        result[source_id] = sorted(scores, key=lambda item: (-item[1], item[0]))[:n_trans]
    return result


def get_vocab(dataset, column, tokenizer=None):
    """Build token/index mappings and observed corpus counts."""
    counts = Counter(chain.from_iterable(example[column] for example in dataset))
    if tokenizer is None:
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        token_to_id = {token: index for index, (token, _) in enumerate(ranked)}
        id_to_token = {index: token for token, index in token_to_id.items()}
        id_to_count = {token_to_id[token]: count for token, count in ranked}
    else:
        token_to_id = tokenizer.get_vocab()
        id_to_token = {index: token for token, index in token_to_id.items()}
        id_to_count = {
            token_to_id[token]: count for token, count in counts.items() if token in token_to_id
        }
    return token_to_id, id_to_token, id_to_count


def most_frequent_ids(counts: dict[int, int], limit: int | None) -> set[int]:
    """Return IDs for the most frequent observed tokens."""
    if limit is None:
        return set(counts)
    if limit < 0:
        raise ValueError("frequency limit cannot be negative")
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return {token_id for token_id, _ in ranked[:limit]}


def _legacy_collocate_ids(vocab, cutoff):
    if cutoff is None or cutoff <= 0:
        return None
    return {token_id for token_id in vocab.values() if token_id < cutoff}


def update_dicts(
    dataset,
    lang1,
    lang2,
    vocab1,
    vocab2,
    cutoff,
    n_lines,
    save_pmi,
    *,
    collocate_ids1=None,
    collocate_ids2=None,
):
    """Build monolingual collocate and cross-language count dictionaries."""
    if collocate_ids1 is None:
        collocate_ids1 = _legacy_collocate_ids(vocab1, cutoff)
    if collocate_ids2 is None:
        collocate_ids2 = _legacy_collocate_ids(vocab2, cutoff)

    def pair_iter(left, right, *, exclude_same=False, allowed_right=None):
        for left_id, right_id in product(left, right):
            if exclude_same and left_id == right_id:
                continue
            if allowed_right is not None and right_id not in allowed_right:
                continue
            yield left_id, right_id

    def nested_counts():
        return defaultdict(lambda: defaultdict(int))

    x_x_counts = nested_counts()
    y_y_counts = nested_counts()
    x_y_counts = nested_counts()
    y_x_counts = nested_counts()
    sequence_lengths1 = []
    sequence_lengths2 = []

    for example in tqdm(dataset, total=n_lines, desc="Counting"):
        if save_pmi:
            sequence_lengths1.append(len(example[lang1]))
            sequence_lengths2.append(len(example[lang2]))

        source_ids = [vocab1[token] for token in example[lang1] if token in vocab1]
        target_ids = [vocab2[token] for token in example[lang2] if token in vocab2]

        for first_id, second_id in pair_iter(
            source_ids,
            source_ids,
            exclude_same=True,
            allowed_right=collocate_ids1,
        ):
            x_x_counts[first_id][second_id] += 1
        for first_id, second_id in pair_iter(
            target_ids,
            target_ids,
            exclude_same=True,
            allowed_right=collocate_ids2,
        ):
            y_y_counts[first_id][second_id] += 1
        for source_id, target_id in pair_iter(source_ids, target_ids):
            x_y_counts[source_id][target_id] += 1
            y_x_counts[target_id][source_id] += 1

    def to_dict(counts):
        return {key: dict(value) for key, value in counts.items()}

    return (
        to_dict(x_x_counts),
        to_dict(y_y_counts),
        to_dict(x_y_counts),
        to_dict(y_x_counts),
        sequence_lengths1,
        sequence_lengths2,
    )
