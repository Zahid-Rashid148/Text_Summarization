"""Text Summarization Models Module.

Strictly aligned with Units I–III of the CSE NLP Syllabus:
- Unit I: Frequency-based & N-Gram statistical sentence scoring
- Unit II: TF-IDF Vector Space Model & Centroid Cosine Similarity
- Unit III: Transformer-based Neural Sequence-to-Sequence Summarization
"""

import math
from typing import List, Dict, Any, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config
from utils.preprocessing import (
    tokenize_sentences,
    tokenize_words,
    remove_stopwords,
    generate_ngrams,
    compute_word_frequencies
)


class FrequencySummarizer:
    """Extractive Summarization using Lexical Frequency & N-Gram Overlap."""

    def __init__(self, n_gram_weight: float = 0.3):
        self.n_gram_weight = n_gram_weight

    def summarize(self, text: str, num_sentences: int = 3) -> Dict[str, Any]:
        sentences = tokenize_sentences(text)
        if not sentences:
            return {"summary": "", "selected_indices": [], "method": "Statistical Frequency & N-Gram Model"}
        
        if len(sentences) <= num_sentences:
            return {
                "summary": " ".join(sentences),
                "selected_indices": list(range(len(sentences))),
                "method": "Statistical Frequency & N-Gram Model"
            }

        # Tokenize and filter stop words across document
        all_words = tokenize_words(text)
        filtered_words = remove_stopwords(all_words)
        if not filtered_words:
            return {
                "summary": " ".join(sentences[:num_sentences]),
                "selected_indices": list(range(num_sentences)),
                "method": "Statistical Frequency & N-Gram Model"
            }

        # Compute unigram & bigram frequency distributions
        unigram_counts = compute_word_frequencies(filtered_words)
        max_freq = max(unigram_counts.values()) if unigram_counts else 1
        normalized_freqs = {w: count / max_freq for w, count in unigram_counts.items()}

        bigrams = generate_ngrams(filtered_words, n=2)
        bigram_counts = dict()
        for bg in bigrams:
            bigram_counts[bg] = bigram_counts.get(bg, 0) + 1
        max_bg_freq = max(bigram_counts.values()) if bigram_counts else 1
        normalized_bg_freqs = {bg: count / max_bg_freq for bg, count in bigram_counts.items()}

        # Score individual sentences based on unigram and bigram salience
        sentence_scores = []
        for idx, sentence in enumerate(sentences):
            sent_words = remove_stopwords(tokenize_words(sentence))
            if not sent_words:
                sentence_scores.append((idx, 0.0))
                continue

            unigram_score = sum(normalized_freqs.get(w, 0.0) for w in sent_words)
            sent_bigrams = generate_ngrams(sent_words, n=2)
            bigram_score = sum(normalized_bg_freqs.get(bg, 0.0) for bg in sent_bigrams)

            # Normalization by sentence length to penalize verbosity bias
            combined_score = (
                (1.0 - self.n_gram_weight) * (unigram_score / len(sent_words)) +
                self.n_gram_weight * (bigram_score / max(1, len(sent_bigrams)))
            )
            sentence_scores.append((idx, combined_score))

        # Rank sentences and retain original chronological sequence
        sentence_scores.sort(key=lambda x: x[1], reverse=True)
        top_indices = sorted([idx for idx, _ in sentence_scores[:num_sentences]])
        summary_sentences = [sentences[i] for i in top_indices]

        return {
            "summary": " ".join(summary_sentences),
            "selected_indices": top_indices,
            "method": "Statistical Frequency & N-Gram Model"
        }


class TfidfSummarizer:
    """Extractive Summarization using TF-IDF Vector Semantics and Centroid Cosine Similarity."""

    def __init__(self, ngram_range=(1, 2)):
        self.ngram_range = ngram_range

    def summarize(self, text: str, num_sentences: int = 3) -> Dict[str, Any]:
        sentences = tokenize_sentences(text)
        if not sentences:
            return {"summary": "", "selected_indices": [], "method": "TF-IDF Centroid Vector Space Model"}

        if len(sentences) <= num_sentences:
            return {
                "summary": " ".join(sentences),
                "selected_indices": list(range(len(sentences))),
                "method": "TF-IDF Centroid Vector Space Model"
            }

        try:
            vectorizer = TfidfVectorizer(ngram_range=self.ngram_range, stop_words="english")
            tfidf_matrix = vectorizer.fit_transform(sentences)
            
            # Sentence scoring via similarity to document centroid vector (Vector Semantics)
            doc_vector = np.asarray(tfidf_matrix.mean(axis=0))
            similarities = cosine_similarity(tfidf_matrix, doc_vector).flatten()

            scored_indices = sorted(
                range(len(similarities)),
                key=lambda i: similarities[i],
                reverse=True
            )
            top_indices = sorted(scored_indices[:num_sentences])
            summary_sentences = [sentences[i] for i in top_indices]

            return {
                "summary": " ".join(summary_sentences),
                "selected_indices": top_indices,
                "method": "TF-IDF Centroid Vector Space Model"
            }
        except Exception:
            return FrequencySummarizer().summarize(text, num_sentences)


class TransformerSummarizer:
    """Abstractive Summarization using Pretrained Transformer Sequence-to-Sequence Architecture."""

    def __init__(self, model_name: str = config.TRANSFORMER_MODEL_NAME):
        self.model_name = model_name
        self.pipeline = None
        self._is_loaded = False

    def load_model(self):
        """Lazy load HuggingFace pipeline to optimize startup memory."""
        if not self._is_loaded:
            try:
                from transformers import pipeline
                self.pipeline = pipeline(
                    "summarization",
                    model=self.model_name,
                    tokenizer=self.model_name
                )
                self._is_loaded = True
            except ImportError:
                raise ImportError(
                    "Neural transformer dependencies ('transformers', 'torch') are not installed. "
                    "Install them or select Extractive TF-IDF or Frequency-based models."
                )

    def summarize(
        self,
        text: str,
        max_length: int = config.DEFAULT_MAX_LENGTH,
        min_length: int = config.DEFAULT_MIN_LENGTH
    ) -> Dict[str, Any]:
        self.load_model()
        cleaned = text.strip()
        if not cleaned:
            return {"summary": "", "method": "Neural Transformer Seq2Seq Model"}

        # Truncate to maximum input length accepted by model
        input_text = cleaned[:config.TRANSFORMER_MAX_INPUT_LENGTH]
        result = self.pipeline(
            input_text,
            max_length=max_length,
            min_length=min_length,
            do_sample=False
        )
        summary_text = result[0]["summary_text"].strip()

        return {
            "summary": summary_text,
            "method": "Neural Transformer Seq2Seq Model"
        }


class TextSummarizer:
    """Unified Facade for Text Summarization Engines."""

    def __init__(self):
        self.freq_summarizer = FrequencySummarizer()
        self.tfidf_summarizer = TfidfSummarizer()
        self.transformer_summarizer = TransformerSummarizer()

    def generate_summary(
        self,
        text: str,
        method: str = "TF-IDF Centroid Vector Space Model",
        num_sentences: int = 3,
        max_length: int = config.DEFAULT_MAX_LENGTH,
        min_length: int = config.DEFAULT_MIN_LENGTH
    ) -> Dict[str, Any]:
        if "Frequency" in method:
            return self.freq_summarizer.summarize(text, num_sentences=num_sentences)
        elif "TF-IDF" in method:
            return self.tfidf_summarizer.summarize(text, num_sentences=num_sentences)
        elif "Transformer" in method or "Neural" in method:
            return self.transformer_summarizer.summarize(
                text, max_length=max_length, min_length=min_length
            )
        else:
            return self.tfidf_summarizer.summarize(text, num_sentences=num_sentences)
