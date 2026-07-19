import pytest

from token2token.methods import rerank, rerank_mp, update_dicts


@pytest.fixture
def cpe_counts():
    return {
        "x2ys": {1: {10: 5, 11: 2}, 2: {10: 3}},
        "x2cnt": {1: 10, 2: 5},
        "x2xs": {1: {2: 4}},
    }


def test_cpe_implementations_agree(cpe_counts):
    serial = rerank(**cpe_counts, width=100, n_trans=5, score_mode="normalized")
    parallel = rerank_mp(
        **cpe_counts,
        width=100,
        n_trans=5,
        num_workers=2,
        score_mode="normalized",
    )

    assert serial.keys() == parallel.keys()
    for source_id in serial:
        assert [target for target, _ in serial[source_id]] == [
            target for target, _ in parallel[source_id]
        ]
        assert [score for _, score in serial[source_id]] == pytest.approx(
            [score for _, score in parallel[source_id]]
        )
    assert serial[1] == pytest.approx([(10, 0.26), (11, 0.2)])


def test_legacy_raw_scores_are_explicitly_scaled(cpe_counts):
    normalized = rerank(**cpe_counts, width=100, n_trans=5, score_mode="normalized")
    legacy = rerank(**cpe_counts, width=100, n_trans=5, score_mode="legacy_raw")

    assert legacy[1][0][1] == pytest.approx(normalized[1][0][1] * cpe_counts["x2cnt"][1])
    assert legacy[2][0][1] == pytest.approx(normalized[2][0][1] * cpe_counts["x2cnt"][2])


def test_cpe_ties_are_ordered_by_target_id():
    result = rerank(
        {1: {11: 2, 10: 2}},
        {1: 4},
        {},
        width=100,
        n_trans=5,
        score_mode="normalized",
    )

    assert result[1] == [(10, 0.5), (11, 0.5)]


def test_cpe_can_filter_nonpositive_scores():
    result = rerank(
        {1: {10: 1}, 2: {10: 2}},
        {1: 2, 2: 2},
        {1: {2: 2}},
        width=100,
        n_trans=5,
        score_mode="normalized",
        min_score=0.0,
    )

    assert result[1] == []


def test_most_frequent_ids_uses_counts_not_numeric_ids():
    from token2token.methods import most_frequent_ids

    counts = {2: 1, 100: 8, 9000: 20}

    assert most_frequent_ids(counts, 2) == {100, 9000}
    assert most_frequent_ids(counts, 0) == set()
    assert most_frequent_ids(counts, None) == {2, 100, 9000}


def test_update_dicts_filters_collocates_by_explicit_frequency_sets():
    dataset = [
        {
            "en": ["rare", "mid", "common"],
            "sr": ["redak", "srednji", "cest"],
        }
    ]
    vocab1 = {"rare": 2, "mid": 100, "common": 9000}
    vocab2 = {"redak": 3, "srednji": 200, "cest": 8000}

    x2xs, y2ys, _, _, _, _ = update_dicts(
        dataset,
        "en",
        "sr",
        vocab1,
        vocab2,
        cutoff=2,
        n_lines=1,
        save_pmi=False,
        collocate_ids1={100, 9000},
        collocate_ids2={200, 8000},
    )

    assert all(set(collocates) <= {100, 9000} for collocates in x2xs.values())
    assert all(set(collocates) <= {200, 8000} for collocates in y2ys.values())
    assert 2 not in {target for collocates in x2xs.values() for target in collocates}
    assert 3 not in {target for collocates in y2ys.values() for target in collocates}


def test_update_dicts_counts_repeated_cross_language_tokens():
    dataset = [{"en": ["a", "a"], "sr": ["b"]}]

    _, _, x2ys, y2xs, _, _ = update_dicts(
        dataset,
        "en",
        "sr",
        {"a": 7},
        {"b": 9},
        cutoff=0,
        n_lines=1,
        save_pmi=False,
        collocate_ids1=set(),
        collocate_ids2=set(),
    )

    assert x2ys == {7: {9: 2}}
    assert y2xs == {9: {7: 2}}
