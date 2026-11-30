"""Helper functions for text analysis, file handling, and metrics calculation.

Supports:
- Lexical and statistical metric computations
- Document compression ratio analysis
- File I/O operations
"""

from typing import Dict, Any
from pathlib import Path
from utils.preprocessing import tokenize_words, tokenize_sentences


def compute_text_statistics(text: str) -> Dict[str, Any]:
    """Calculate comprehensive lexical statistics for a given text.
    
    Includes character count, word count, sentence count, and average sentence length.
    """
    if not text or not text.strip():
        return {
            "char_count": 0,
            "word_count": 0,
            "sentence_count": 0,
            "avg_sentence_length": 0.0,
            "estimated_reading_time_sec": 0.0
        }

    sentences = tokenize_sentences(text)
    words = tokenize_words(text)
    
    char_count = len(text)
    word_count = len(words)
    sentence_count = len(sentences)
    avg_sentence_length = round(word_count / sentence_count, 2) if sentence_count > 0 else 0.0
    # Standard silent reading speed ~ 200 words per minute (approx. 3.33 words/sec)
    estimated_reading_time_sec = round((word_count / 200.0) * 60, 1)

    return {
        "char_count": char_count,
        "word_count": word_count,
        "sentence_count": sentence_count,
        "avg_sentence_length": avg_sentence_length,
        "estimated_reading_time_sec": estimated_reading_time_sec
    }


def compute_compression_ratio(original_text: str, summary_text: str) -> Dict[str, float]:
    """Compute reduction percentages based on character and word counts."""
    orig_stats = compute_text_statistics(original_text)
    summ_stats = compute_text_statistics(summary_text)

    orig_words = orig_stats["word_count"]
    summ_words = summ_stats["word_count"]

    if orig_words == 0:
        reduction_percentage = 0.0
        compression_ratio = 1.0
    else:
        reduction_percentage = round(((orig_words - summ_words) / orig_words) * 100, 2)
        compression_ratio = round(summ_words / orig_words, 4)

    return {
        "original_words": orig_words,
        "summary_words": summ_words,
        "reduction_percentage": max(0.0, reduction_percentage),
        "compression_ratio": max(0.0, compression_ratio)
    }


def read_text_file(file_path: Path) -> str:
    """Safely read content from a text file."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()
