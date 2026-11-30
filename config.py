"""Configuration module for the NLP Text Summarization System.

Centralized configurations for:
- Web Application Server (Flask)
- Lexical Preprocessing & N-Gram Modeling
- Statistical Extractive Summarization (Frequency, TF-IDF Centroid Vector Space)
- Neural Sequence-to-Sequence Models (Pretrained Transformers)
"""

import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
SAMPLE_TEXT_PATH = DATA_DIR / "sample.txt"

# Web Server Configuration
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 5000
SERVER_DEBUG = True

# Preprocessing Settings
MIN_SENTENCE_LENGTH = 10  # Minimum characters to qualify as a valid sentence
N_GRAM_RANGE = (1, 2)     # Unigrams and Bigrams for lexical analysis

# Statistical Extractive Summarization Settings
DEFAULT_SUMMARY_RATIO = 0.3  # Fraction of total sentences to extract
MIN_SUMMARY_SENTENCES = 2
MAX_SUMMARY_SENTENCES = 10

# Neural Abstractive Summarization Settings
TRANSFORMER_MODEL_NAME = "sshleifer/distilbart-cnn-12-6"
TRANSFORMER_MAX_INPUT_LENGTH = 1024
DEFAULT_MIN_LENGTH = 30
DEFAULT_MAX_LENGTH = 130
