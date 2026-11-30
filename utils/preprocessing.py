"""Text Preprocessing and Foundational NLP Module.

Implements core text processing routines:
- Text Preprocessing & Cleaning (Regex-based normalization)
- Tokenization (Sentence segmentation & Word tokenization)
- Lexical Processing (Stop-word filtering & Frequency analysis)
- N-Gram Language Modeling (Unigrams, Bigrams, N-grams)
- Dynamic Programming Minimum Edit Distance (Levenshtein metric)
"""

import re
from typing import List, Tuple, Dict
from collections import Counter
import config

# Built-in standard English stop words (Unit I: Corpus-based processing)
# Self-contained to guarantee deterministic execution without network dependency
STANDARD_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can't", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i",
    "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
    "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she",
    "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves"
}


def clean_text(text: str) -> str:
    """Preprocess raw text by normalizing whitespaces and non-printable characters.
    
    Unit I: Text Preprocessing & Regular Expressions.
    """
    if not text or not isinstance(text, str):
        return ""
    # Normalize multiple whitespace, carriage returns, and tabs to a single space
    cleaned = re.sub(r"[\r\n\t]+", " ", text)
    # Remove control characters while retaining standard punctuation
    cleaned = re.sub(r"[^\x20-\x7E\u00A0-\u024F\u2010-\u2027]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def tokenize_sentences(text: str) -> List[str]:
    """Segment a continuous text into individual sentences using rule-based regex.
    
    Unit I: Sentence Tokenization & Boundary Detection.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return []
    
    # Sentence boundary regex accounting for abbreviations and punctuation
    raw_sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'\(])", cleaned)
    
    sentences = [
        s.strip()
        for s in raw_sentences
        if len(s.strip()) >= config.MIN_SENTENCE_LENGTH
    ]
    return sentences


def tokenize_words(text: str, lower: bool = True) -> List[str]:
    """Tokenize text into alphanumeric lexical units using regex.
    
    Unit I: Word Tokenization.
    """
    if not text:
        return []
    target = text.lower() if lower else text
    tokens = re.findall(r"\b[a-zA-Z0-9]+(?:'[a-zA-Z0-9]+)?\b", target)
    return tokens


def remove_stopwords(tokens: List[str]) -> List[str]:
    """Filter out non-informative high-frequency stop words.
    
    Unit I: Corpus-Based Processing.
    """
    return [token for token in tokens if token.lower() not in STANDARD_STOPWORDS]


def generate_ngrams(tokens: List[str], n: int = 2) -> List[Tuple[str, ...]]:
    """Generate contiguous sequence of n items from a given token list.
    
    Unit I: N-Gram Language Models.
    """
    if not tokens or n < 1 or len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def compute_word_frequencies(tokens: List[str]) -> Dict[str, int]:
    """Calculate absolute frequency distribution of lexical tokens.
    
    Unit I: Statistical Corpus Distribution.
    """
    return dict(Counter(tokens))


def minimum_edit_distance(source: str, target: str) -> int:
    """Compute Levenshtein distance using Dynamic Programming.
    
    Cost Model: Insertion = 1, Deletion = 1, Substitution = 2 (standard NLP convention).
    Unit I: Minimum Edit Distance.
    """
    n, m = len(source), len(target)
    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if source[i - 1] == target[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(
                    dp[i - 1][j] + 1,      # Deletion
                    dp[i][j - 1] + 1,      # Insertion
                    dp[i - 1][j - 1] + 2   # Substitution
                )

    return dp[n][m]
