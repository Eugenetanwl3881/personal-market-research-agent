import pytest

from market_research.text_utils import clip_news_excerpt


@pytest.mark.parametrize("text,limit,expected", [
    ("", 10, ""),
    ("Short excerpt without punctuation", 100, "Short excerpt without punctuation"),
    ("  First\n sentence.\t Second one.  ", 100, "First sentence. Second one."),
    ("First sentence. Second sentence continues beyond the limit.", 28, "First sentence."),
    ("One. Two! Three? A longer unfinished sentence follows", 20, "One. Two! Three?"),
    ('She said, "Sales grew." More details follow here.', 27, 'She said, "Sales grew."'),
    ("Sales rose… Further details continue here.", 18, "Sales rose…"),
    ("Revenue increased sharply during the quarter", 20, "Revenue increased"),
    ("Revenue increased sharply", 17, "Revenue increased"),
    ("Revenue increased sharply", 18, "Revenue increased"),
    ("abcdefghij", 5, "abcde"),
    ("A sentence.", 0, ""),
    ("A sentence.", 11, "A sentence."),
    ("Sales were 12.50 dollars and still growing", 14, "Sales were"),
    ("Apple Inc. reported rising revenue across regions", 28, "Apple Inc. reported rising"),
    ("U.S. sales rose across several regions", 20, "U.S. sales rose"),
])
def test_excerpt_clipping(text, limit, expected):
    result = clip_news_excerpt(text, limit)
    assert result == expected
    assert len(result) <= limit
    assert clip_news_excerpt(result, limit) == result


def test_negative_excerpt_budget_is_rejected():
    with pytest.raises(ValueError, match="must not be negative"):
        clip_news_excerpt("Text", -1)


def test_clipping_does_not_add_punctuation_or_complete_partial_sentences():
    assert clip_news_excerpt("First fact. Already incomplete", 100) == "First fact. Already incomplete"
