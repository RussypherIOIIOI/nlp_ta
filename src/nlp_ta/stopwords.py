"""Stopword lists for the offline text stages.

The base lists come from stopwords-iso (stopwordsiso, MIT), which covers all
eleven tier 1 languages. Those lists are broad: the English one includes
"bill" and "problem". One rule adapts them to this domain: any word in the
language's telecom terms is never a stopword.
"""

from __future__ import annotations

from functools import cache

import stopwordsiso

from nlp_ta.domain import lexicon_words
from nlp_ta.languages import primary_subtag


@cache
def stopwords(language: str) -> frozenset[str]:
    code = primary_subtag(language)
    if not stopwordsiso.has_lang(code):
        return frozenset()
    base = frozenset(word.casefold() for word in stopwordsiso.stopwords(code))
    return base - lexicon_words(code)
