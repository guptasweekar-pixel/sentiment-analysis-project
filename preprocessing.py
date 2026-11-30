"""Text cleaning shared by training, notebook and Streamlit inference."""
import html
import re
from typing import Iterable

# Expand common contractions before punctuation cleanup so negation survives.
_CONTRACTIONS = {
    "can't": "cannot", "won't": "will not", "shan't": "shall not",
    "ain't": "is not", "n't": " not", "'re": " are", "'ve": " have",
    "'ll": " will", "'d": " would", "'m": " am",
}
_URL = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_NON_LETTER = re.compile(r"[^a-z\s]")
_SPACES = re.compile(r"\s+")


def clean_text(text: object) -> str:
    """Lowercase and normalize one review; keep negation words for sentiment."""
    value = html.unescape(str(text)).lower()
    value = _URL.sub(" ", value)
    for contraction, expanded in _CONTRACTIONS.items():
        value = value.replace(contraction, expanded)
    value = _NON_LETTER.sub(" ", value)
    return _SPACES.sub(" ", value).strip()


def preprocess_texts(texts: Iterable[object]) -> list[str]:
    """Return cleaned text records while preserving one output per input."""
    return [clean_text(text) for text in texts]
