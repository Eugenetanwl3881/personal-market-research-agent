"""Small deterministic text-formatting helpers."""

import re


_SENTENCE_END = re.compile(r'''[.!?…]+[”’"')\]]*(?=\s|$)''')
_ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "inc", "corp", "ltd", "vs", "etc"}


def clip_news_excerpt(text: str, limit: int = 1200) -> str:
    """Prefer a complete sentence within a hard character budget.

    Normalize whitespace first. When no sentence fits, use a word boundary, or
    a hard cut for a single oversized word. Sentence detection is a lightweight
    heuristic: decimals and common English abbreviations are not sentence ends.
    """
    if limit < 0:
        raise ValueError("Excerpt character limit must not be negative.")
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    if limit == 0:
        return ""

    end = None
    # Match against the original text, not a sliced prefix: a cut immediately
    # after the decimal point in 12.50 must not invent a sentence boundary.
    for match in _SENTENCE_END.finditer(text):
        if match.end() > limit:
            break
        if text[match.start()] == ".":
            word = re.search(r"([A-Za-z][A-Za-z.]*)$", text[:match.start()])
            if word and (word[0].lower() in _ABBREVIATIONS
                         or re.fullmatch(r"(?:[A-Za-z]\.)*[A-Za-z]", word[0])):
                continue
        end = match.end()
    if end is not None:
        return text[:end]

    prefix = text[:limit]
    if text[limit].isspace():
        return prefix.rstrip()
    return prefix.rpartition(" ")[0] or prefix.rstrip()
