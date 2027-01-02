import pytest

from tribe_ads.agreement import agreement, word_share


def test_agreement_counts_and_rates():
    a = agreement([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert (a["tp"], a["fp"], a["fn"], a["tn"]) == (2, 1, 1, 1)
    assert a["precision"] == a["recall"] == pytest.approx(0.667)
    assert a["agreement"] == 0.6
    assert a["kappa"] == pytest.approx(0.167)


def test_agreement_with_no_positive_is_none_not_an_error():
    a = agreement([0, 0], [0, 0])
    assert a["precision"] is None and a["recall"] is None and a["kappa"] is None


def test_word_share_splits_words_over_seconds_and_does_not_count_overlap_twice():
    share = word_share([(0.5, 1.25), (1.0, 1.25), (9.0, 12.0)], 3)
    assert share == pytest.approx([0.5, 0.25, 0.0])
