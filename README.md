# Professional Text Summarization & Lexical Analytics Suite

An enterprise-grade, multi-paradigm Natural Language Processing (NLP) system combining foundational statistical modeling, high-dimensional vector spaces, and neural sequence-to-sequence transformers for automated text summarization and lexical evaluation.

---

## 📌 Architecture Overview

The system provides a unified framework supporting both **Extractive Statistical** and **Abstractive Neural** paradigms:

1. **Statistical Frequency & N-Gram Model:** Sentence salience estimation leveraging normalized term frequencies and contiguous unigram/bigram co-occurrence statistical modeling.
2. **TF-IDF Centroid Vector Space Model:** High-dimensional term frequency-inverse document frequency vector representations with document centroid cosine similarity scoring.
3. **Neural Transformer Seq2Seq Model:** Deep sequence-to-sequence generation utilizing pretrained self-attention transformer checkpoints (`distilbart-cnn-12-6`).

---

## 🔬 Core Methodologies

| Module | Core Algorithms | Technical Implementation |
| :--- | :--- | :--- |
| **Lexical Processing & Normalization** | Regular Expressions, Sentence Segmentation, Word Tokenization, Lexical Filtering | `utils/preprocessing.py`<br>• Rule-based boundary detection<br>• Regex whitespace and character normalization<br>• Stop-word elimination<br>• Unigram & Bigram language extraction |
| **String Similarity & Edit Distance** | Wagner-Fischer Dynamic Programming | `utils/preprocessing.py`<br>• Dynamic programming Levenshtein minimum edit distance with standard cost model |
| **Vector Space Modeling** | TF-IDF, Vector Semantics, Centroid Cosine Similarity | `models/summarizer.py`<br>• Vector space transformation<br>• Cosine distance ranking against document centroid |
| **Sequence-to-Sequence Modeling** | Self-Attention Neural Transformers | `models/summarizer.py`<br>• Pretrained encoder-decoder transformer pipeline |

---

## 📂 Project Structure

```text
TextSummarization/
│
├── app.py                  # Flask REST API Web Server & Controller
├── config.py               # Centralized configuration and model hyperparameters
├── requirements.txt        # Core project dependencies (Flask, scikit-learn, etc.)
├── README.md               # Architecture documentation
│
├── models/
│   └── summarizer.py       # Summarization engine (Frequency, TF-IDF, and Transformer)
│
├── utils/
│   ├── preprocessing.py    # Foundational NLP preprocessing & algorithmic routines
│   └── helpers.py          # Metric evaluations, statistics, and file utilities
│
├── data/
│   └── sample.txt          # Domain benchmark corpus
│
├── templates/
│   └── index.html          # Responsive Web Dashboard Interface
│
└── static/
    ├── css/style.css       # Enterprise Theme Styling
    └── js/main.js          # Asynchronous REST Client & Analytics Controller
```

---

## 🚀 Installation & Execution

### 1. Prerequisites
- Python 3.10 to 3.12 installed on system.

### 2. Install Required Dependencies
Open a terminal in the project root directory and execute:
```bash
pip install -r requirements.txt
```

### 3. Launch the Application
Run the Flask web server:
```bash
python app.py
```
Open your browser and navigate to:
```text
http://127.0.0.1:5000
```

---

## 💡 Key Features

- **Multi-Algorithm Summarization Engine:** Select between statistical extractive algorithms and deep neural sequence models.
- **Lexical & Compression Metrics:** Character count, word count, sentence count, information reduction percentage, and reading time analytics.
- **Algorithmic Analytics Workbench:**
  - **Tokenization & N-Gram Distribution:** Visualizes top salient unigrams and contiguous bigram phrase associations.
  - **Dynamic Programming Edit Distance:** Quantitative lexical disparity calculation.
  - **Vector Space Inspection:** Sentence vector segmentation and centroid ranking.
- **Executive Report Export:** Instant download of generated summaries with comprehensive evaluation metrics.
