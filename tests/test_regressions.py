"""Regression tests for defects found during Phase 0 and the CLI run."""
from aistudio.data import Record
from aistudio.data.clean import CleanConfig, clean, detect_language, language_filter


def test_stopword_free_english_is_not_dropped_as_foreign():
    # Found by the CLI run: these short English texts have no stopwords and were dropped.
    recs = [Record(text="return jacket number 1 now", label="returns"),
            Record(text="what time open saturday 2", label="hours"),
            Record(text="where is parcel 3 please", label="tracking")]
    assert detect_language("return jacket number 1 now") == "unknown"
    kept, _ = clean(recs, CleanConfig(near_dedupe_threshold=0.99))
    assert {r.label for r in kept} == {"returns", "hours", "tracking"}


def test_non_latin_text_is_still_identified_as_other():
    assert detect_language("这是一个测试句子") == "other"


def test_unknown_language_can_be_dropped_on_request():
    recs = [Record(text="return jacket number 1 now", label="returns")]
    assert language_filter(recs, ("en",), keep_unknown=False) == []


def test_clean_warns_when_a_whole_label_disappears():
    recs = [Record(text="this is english text here", label="en"),
            Record(text="ceci est un texte français", label="fr")]
    kept, report = clean(recs, CleanConfig(allowed_languages=("en",), keep_unknown_language=False))
    assert {r.label for r in kept} == {"en"}
    assert any("'fr'" in w for w in report.warnings)
    assert "WARNING" in report.summary()


def test_redaction_catches_ssn_and_luhn_valid_cards_only():
    from aistudio.data.clean import redact
    recs = [Record(text="ssn 123-45-6789 and card 4111 1111 1111 1111", label="a"),
            Record(text="order number 4111 1111 1111 1112 shipped", label="a")]  # fails Luhn
    out, counts = redact(recs)
    assert "[SSN]" in out[0].text and "[CARD]" in out[0].text
    assert "4111 1111 1111 1112" in out[1].text  # not redacted: not a valid card number
    assert counts["ssn"] == 1 and counts["card"] == 1 and counts["phone"] == 0
