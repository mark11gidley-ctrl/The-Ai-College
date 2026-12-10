from aistudio.text import ngrams


def test_bigram_and_unigram_output_is_unchanged():
    toks = "cat sat mat"
    assert ngrams(toks, 1) == ["cat", "sat", "mat"]
    assert ngrams(toks, 2) == ["cat", "sat", "mat", "cat_sat", "sat_mat"]


def test_trigrams_added_only_for_n_max_3():
    out = ngrams("cat sat mat dog", 3)
    assert "cat_sat_mat" in out and "sat_mat_dog" in out
    assert len(out) == 4 + 3 + 2
