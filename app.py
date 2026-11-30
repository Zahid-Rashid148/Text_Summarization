"""Flask Web Application Server for Text Summarization & Lexical Analytics.

Professional Full-Stack Implementation:
- Flask REST API Engine
- Lexical Preprocessing & Dynamic Programming String Distance
- TF-IDF Vector Space & Statistical Frequency Summarization
- Neural Sequence-to-Sequence Abstractive Transformers
"""

from flask import Flask, render_template, request, jsonify
import config
from utils.helpers import (
    compute_text_statistics,
    compute_compression_ratio,
    read_text_file
)
from utils.preprocessing import (
    tokenize_sentences,
    tokenize_words,
    remove_stopwords,
    generate_ngrams,
    compute_word_frequencies,
    minimum_edit_distance
)
from models.summarizer import TextSummarizer

app = Flask(__name__)

# Initialize single summarizer facade instance
summarizer = TextSummarizer()


@app.route("/")
def index():
    """Render the primary dashboard interface."""
    return render_template("index.html")


@app.route("/api/sample", methods=["GET"])
def get_sample_document():
    """Retrieve the benchmark academic reference corpus."""
    try:
        sample_text = read_text_file(config.SAMPLE_TEXT_PATH)
        return jsonify({"success": True, "text": sample_text})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/summarize", methods=["POST"])
def summarize_document():
    """Generate summary using selected NLP algorithm engine."""
    try:
        data = request.get_json(force=True)
        text = data.get("text", "").strip()
        method = data.get("method", "TF-IDF Centroid Vector Space Model")
        num_sentences = int(data.get("num_sentences", 3))
        max_length = int(data.get("max_length", config.DEFAULT_MAX_LENGTH))
        min_length = int(data.get("min_length", config.DEFAULT_MIN_LENGTH))

        if not text:
            return jsonify({"success": False, "error": "Source text is empty"}), 400

        # Execute summarization
        result = summarizer.generate_summary(
            text=text,
            method=method,
            num_sentences=num_sentences,
            max_length=max_length,
            min_length=min_length
        )

        summary_text = result.get("summary", "")
        applied_method = result.get("method", method)

        # Compute document & summary lexical metrics
        source_stats = compute_text_statistics(text)
        summary_stats = compute_text_statistics(summary_text)
        compression = compute_compression_ratio(text, summary_text)

        return jsonify({
            "success": True,
            "summary": summary_text,
            "method": applied_method,
            "source_stats": source_stats,
            "summary_stats": summary_stats,
            "compression": compression
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/analyze", methods=["POST"])
def analyze_lexical_structure():
    """Perform detailed lexical inspection: unigrams, bigrams, sentence vectorization."""
    try:
        data = request.get_json(force=True)
        text = data.get("text", "").strip()

        if not text:
            return jsonify({"success": False, "error": "Text is empty"}), 400

        sentences = tokenize_sentences(text)
        words = tokenize_words(text)
        filtered_words = remove_stopwords(words)

        freqs = compute_word_frequencies(filtered_words)
        top_unigrams = [
            {"term": term, "frequency": count}
            for term, count in sorted(freqs.items(), key=lambda x: x[1], reverse=True)[:10]
        ]

        bigram_tuples = generate_ngrams(filtered_words, n=2)
        top_bigrams = [f"{bg[0]} {bg[1]}" for bg in bigram_tuples[:10]]

        return jsonify({
            "success": True,
            "total_sentences": len(sentences),
            "total_words": len(words),
            "top_unigrams": top_unigrams,
            "top_bigrams": top_bigrams,
            "sample_sentences": sentences[:5]
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/edit-distance", methods=["POST"])
def calculate_edit_distance():
    """Compute Wagner-Fischer Dynamic Programming Minimum Edit Distance."""
    try:
        data = request.get_json(force=True)
        source = data.get("source", "").strip()
        target = data.get("target", "").strip()

        if not source or not target:
            return jsonify({"success": False, "error": "Both terms required"}), 400

        distance = minimum_edit_distance(source, target)
        return jsonify({
            "success": True,
            "source": source,
            "target": target,
            "distance": distance
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == "__main__":
    print(f"Starting NLP Text Summarization Web Server on http://{config.SERVER_HOST}:{config.SERVER_PORT}")
    app.run(host=config.SERVER_HOST, port=config.SERVER_PORT, debug=config.SERVER_DEBUG)
